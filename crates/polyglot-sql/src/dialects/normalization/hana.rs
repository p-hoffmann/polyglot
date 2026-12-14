//! Lower HANA system relations while respecting lexical CTE scope, sequence calls, and
//! `UPSERT … WITH PRIMARY KEY` for targets with `INSERT … ON CONFLICT`.

use crate::dialects::DialectType;
use crate::error::{Error, Result};
use crate::expressions::*;
use crate::traversal::ExpressionWalk;
use std::collections::BTreeMap;

fn is_name(identifier: &Identifier, name: &str) -> bool {
    if identifier.quoted {
        identifier.name == name
    } else {
        identifier.name.eq_ignore_ascii_case(name)
    }
}

fn with_clause(expression: &mut Expression) -> Option<&mut Option<With>> {
    match expression {
        Expression::Select(s) => Some(&mut s.with),
        Expression::Union(s) => Some(&mut s.with),
        Expression::Intersect(s) => Some(&mut s.with),
        Expression::Except(s) => Some(&mut s.with),
        Expression::Insert(s) => Some(&mut s.with),
        Expression::Update(s) => Some(&mut s.with),
        Expression::Delete(s) => Some(&mut s.with),
        Expression::CreateTable(s) => Some(&mut s.with_cte),
        Expression::Pivot(s) => Some(&mut s.with),
        _ => None,
    }
}

pub(super) fn lower_dummy(mut expression: Expression, target: DialectType) -> Result<Expression> {
    visit(&mut expression, false, target)?;
    Ok(expression)
}

fn visit(expression: &mut Expression, shadowed: bool, target: DialectType) -> Result<()> {
    #[cfg(feature = "stacker")]
    {
        stacker::maybe_grow(1024 * 1024, 8 * 1024 * 1024, || {
            visit_inner(expression, shadowed, target)
        })
    }
    #[cfg(not(feature = "stacker"))]
    {
        visit_inner(expression, shadowed, target)
    }
}

fn visit_inner(expression: &mut Expression, mut shadowed: bool, target: DialectType) -> Result<()> {
    if let Some((path, function)) = sequence_reference(expression) {
        // PostgreSQL and DuckDB read the sequence name from a string, with identifier rules.
        let name = path
            .iter()
            .map(|part| {
                if part.quoted {
                    format!("\"{}\"", part.name.replace('"', "\"\""))
                } else {
                    part.name.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(".");
        *expression = Expression::Function(Box::new(Function::new(
            function,
            vec![Expression::string(name)],
        )));
        return Ok(());
    }
    if let Expression::Select(select) = expression {
        // Hints are dropped. Validation has rejected the other HANA query options, so the
        // query loses its source binding and gets the ordinary target rewrites.
        if !select.query_hints.is_empty() {
            select.query_hints.clear();
            select.source_dialect = None;
        }
    }
    if let Expression::Dot(dot) = expression {
        if matches!(&dot.this, Expression::Column(column)
            if is_name(&column.name, "DUMMY") && column.table.as_ref().is_some_and(|name| is_name(name, "SYS")))
        {
            // Replacing a schema-qualified relation with an alias can change
            // binding in correlated queries. Require an explicit source alias.
            return Err(Error::unsupported(
                "Schema-qualified HANA DUMMY columns require an explicit table alias",
                target.to_string(),
            ));
        }
    }
    // A non-recursive CTE sees preceding CTEs, but not its own alias. Temporarily
    // detach WITH so the generic child walk does not visit its bodies twice.
    let mut with = with_clause(expression).and_then(Option::take);
    if let Some(with) = &mut with {
        if with.recursive && with.ctes.iter().any(|cte| is_name(&cte.alias, "DUMMY")) {
            shadowed = true;
        }
        for cte in &mut with.ctes {
            visit(&mut cte.this, shadowed, target)?;
            shadowed |= is_name(&cte.alias, "DUMMY");
        }
        if let Some(search) = &mut with.search {
            visit(search, shadowed, target)?;
        }
    }

    if let Expression::Table(table) = expression {
        let system_schema = table.schema.as_ref().is_some_and(|s| is_name(s, "SYS"));
        if is_name(&table.name, "DUMMY")
            && table.catalog.is_none()
            && (system_schema || table.schema.is_none() && !shadowed)
        {
            if !matches!(
                target,
                DialectType::DuckDB
                    | DialectType::PostgreSQL
                    | DialectType::Trino
                    | DialectType::Presto
                    | DialectType::Athena
                    | DialectType::Dune
                    | DialectType::CockroachDB
                    | DialectType::Materialize
                    | DialectType::RisingWave
            ) || table.when.is_some()
                || table.only
                || table.final_
                || table.table_sample.is_some()
                || !table.hints.is_empty()
                || table.system_time.is_some()
                || !table.partitions.is_empty()
                || table.identifier_func.is_some()
                || table.changes.is_some()
                || table.version.is_some()
            {
                return Err(Error::unsupported(
                    "HANA DUMMY relation with no verified target mapping",
                    target.to_string(),
                ));
            }
            // SAP's system table is one row, one column named DUMMY, value 'X'.
            // Keeping that row as a derived table preserves *, aliases, joins,
            // predicates and aggregate cardinality, unlike dropping FROM blindly.
            let mut row = Select::new();
            row.expressions.push(Expression::Alias(Box::new(Alias::new(
                Expression::string("X"),
                Identifier::new("DUMMY"),
            ))));
            row.leading_comments = std::mem::take(&mut table.leading_comments);
            row.leading_comments.append(&mut table.trailing_comments);
            let subquery = Subquery {
                this: Expression::Select(Box::new(row)),
                alias: Some(table.alias.clone().unwrap_or_else(|| table.name.clone())),
                alias_explicit_as: true,
                column_aliases: table.column_aliases.clone(),
                alias_keyword: None,
                order_by: None,
                limit: None,
                offset: None,
                distribute_by: None,
                sort_by: None,
                cluster_by: None,
                lateral: false,
                modifiers_inside: true,
                trailing_comments: Vec::new(),
                inferred_type: None,
            };
            *expression = Expression::Subquery(Box::new(subquery));
        }
    }

    let mut result = Ok(());
    crate::ast_children::for_each_child_mut(expression, |child| {
        if result.is_ok() {
            result = visit(child, shadowed, target);
        }
    });
    if let Some(slot) = with_clause(expression) {
        *slot = with;
    }
    result
}

/// `seq.NEXTVAL` or `schema.seq.NEXTVAL` (and CURRVAL): the sequence's qualified name and the
/// function.
pub(in crate::dialects) fn sequence_reference(
    expression: &Expression,
) -> Option<(Vec<Identifier>, &'static str)> {
    let (field, path) = match expression {
        Expression::Column(column) => (&column.name, vec![column.table.clone()?]),
        Expression::Dot(dot) => match &dot.this {
            Expression::Column(column) => {
                let mut path: Vec<Identifier> = column.table.iter().cloned().collect();
                path.push(column.name.clone());
                (&dot.field, path)
            }
            _ => return None,
        },
        _ => return None,
    };
    if field.quoted {
        return None;
    }
    if field.name.eq_ignore_ascii_case("NEXTVAL") {
        Some((path, "NEXTVAL"))
    } else if field.name.eq_ignore_ascii_case("CURRVAL") {
        Some((path, "CURRVAL"))
    } else {
        None
    }
}

/// Lower-case names and aliases of the tables and derived tables in `expression`.
pub(in crate::dialects) fn relation_names(expression: &Expression) -> Vec<String> {
    let mut names = Vec::new();
    for node in expression.dfs() {
        match node {
            Expression::Table(table) => {
                names.push(table.name.name.to_ascii_lowercase());
                if let Some(alias) = &table.alias {
                    names.push(alias.name.to_ascii_lowercase());
                }
            }
            Expression::Subquery(subquery) => {
                if let Some(alias) = &subquery.alias {
                    names.push(alias.name.to_ascii_lowercase());
                }
            }
            _ => {}
        }
    }
    names
}

/// `UPSERT t (cols) VALUES (row) WITH PRIMARY KEY` as `INSERT … ON CONFLICT (keys) DO UPDATE`
/// on PostgreSQL and DuckDB, when `keys` names the key columns of `t`. Anything else stays an
/// UPSERT, which has no mapping.
pub(in crate::dialects) fn lower_upsert(
    expression: Expression,
    keys: &BTreeMap<String, Vec<String>>,
    target: DialectType,
) -> Result<Expression> {
    let Expression::Upsert(upsert) = expression else {
        return Ok(expression);
    };
    let key_names = keys
        .iter()
        .find(|(table, _)| is_name(&upsert.table.name, table))
        .map(|(_, columns)| columns);
    let Some(key_names) =
        key_names.filter(|_| matches!(target, DialectType::PostgreSQL | DialectType::DuckDB))
    else {
        return Ok(Expression::Upsert(upsert));
    };
    let unsupported =
        |what: String| Error::unsupported(format!("HANA UPSERT {what}"), target.to_string());
    if !upsert.primary_key
        || upsert.condition.is_some()
        || upsert.partition.is_some()
        || upsert.columns.is_empty()
        || key_names.is_empty()
    {
        return Err(unsupported(
            "needs WITH PRIMARY KEY, a column list and key columns".to_owned(),
        ));
    }
    let row = match &upsert.source {
        Expression::Values(values)
            if values.expressions.len() == 1
                && values.alias.is_none()
                && values.expressions[0].expressions.len() == upsert.columns.len() =>
        {
            values.expressions[0].expressions.clone()
        }
        _ => {
            return Err(unsupported(
                "needs one VALUES row for its column list".to_owned(),
            ))
        }
    };
    let mut conflict_keys = Vec::new();
    for key in key_names {
        let column = upsert
            .columns
            .iter()
            .find(|column| is_name(column, key))
            .ok_or_else(|| unsupported(format!("key column {key} is not in its column list")))?;
        conflict_keys.push(Expression::Identifier(column.clone()));
    }
    let updates: Vec<Expression> = upsert
        .columns
        .iter()
        .filter(|column| !key_names.iter().any(|key| is_name(column, key)))
        .map(|column| {
            let excluded = Expression::boxed_column(Column {
                name: column.clone(),
                table: Some(Identifier::new("EXCLUDED")),
                join_mark: false,
                trailing_comments: Vec::new(),
                span: None,
                inferred_type: None,
            });
            Expression::Eq(Box::new(BinaryOp::new(
                Expression::Identifier(column.clone()),
                excluded,
            )))
        })
        .collect();
    let action = if updates.is_empty() {
        Expression::Identifier(Identifier::new("NOTHING"))
    } else {
        Expression::Tuple(Box::new(Tuple {
            expressions: updates,
        }))
    };
    let on_conflict = Expression::OnConflict(Box::new(OnConflict {
        duplicate: None,
        expressions: Vec::new(),
        action: Some(Box::new(action)),
        conflict_keys: Some(Box::new(Expression::Tuple(Box::new(Tuple {
            expressions: conflict_keys,
        })))),
        index_predicate: None,
        constraint: None,
        where_: None,
    }));
    let upsert = *upsert;
    Ok(Expression::Insert(Box::new(Insert {
        table: upsert.table,
        columns: upsert.columns,
        values: vec![row],
        query: None,
        overwrite: false,
        partition: Vec::new(),
        directory: None,
        returning: Vec::new(),
        output: None,
        on_conflict: Some(Box::new(on_conflict)),
        leading_comments: Vec::new(),
        if_exists: false,
        with: None,
        ignore: false,
        source_alias: None,
        alias: None,
        alias_explicit_as: false,
        default_values: false,
        by_name: false,
        conflict_action: None,
        is_replace: false,
        replace_where: None,
        replace_using: Vec::new(),
        source: None,
        hint: None,
        function_target: None,
        partition_by: None,
        settings: Vec::new(),
    })))
}

/// HANA divides exactly: the quotient of two integers is a DECIMAL (`7 / 2` is 3.5).
/// PostgreSQL's integer division truncates, so there the dividend of every `/` becomes a
/// DECIMAL unless an operand is statically not an integer. DuckDB's `/` already divides exactly.
pub(in crate::dialects) fn exact_division(
    expression: Expression,
    target: DialectType,
) -> Result<Expression> {
    if target != DialectType::PostgreSQL {
        return Ok(expression);
    }
    // Bottom-up: a nested division is already exact when its parent is looked at.
    crate::traversal::transform_all(expression, &|expression| {
        let Expression::Div(mut division) = expression else {
            return Ok(expression);
        };
        if !non_integer(&division.left) && !non_integer(&division.right) {
            let left = std::mem::replace(&mut division.left, Expression::Null(Null));
            division.left = super::operators::cast_expr(
                left,
                DataType::Decimal {
                    precision: None,
                    scale: None,
                },
            );
        }
        Ok(Expression::Div(division))
    })
}

/// Whether HANA types `expression` as a fractional number without looking at column types: a
/// literal with a decimal point or an exponent, a conversion to DECIMAL, DOUBLE or REAL, a
/// quotient, or arithmetic on one of those.
fn non_integer(expression: &Expression) -> bool {
    match expression {
        Expression::Literal(literal) => {
            matches!(literal.as_ref(), Literal::Number(n) if n.contains(['.', 'e', 'E']))
        }
        Expression::Paren(p) => non_integer(&p.this),
        Expression::Neg(n) => non_integer(&n.this),
        Expression::Div(_) => true,
        Expression::Add(op) | Expression::Sub(op) | Expression::Mul(op) => {
            non_integer(&op.left) || non_integer(&op.right)
        }
        Expression::Cast(cast) => match &cast.to {
            DataType::Decimal { .. } | DataType::Double { .. } | DataType::Float { .. } => true,
            DataType::Hana { hana_type } => matches!(
                hana_type.name.as_str(),
                "DECIMAL" | "SMALLDECIMAL" | "DOUBLE" | "REAL" | "FLOAT"
            ),
            _ => false,
        },
        Expression::Function(f) => {
            f.source_dialect == Some(DialectType::HANA)
                && !f.quoted
                && ["TO_DECIMAL", "TO_SMALLDECIMAL", "TO_DOUBLE", "TO_REAL"]
                    .iter()
                    .any(|name| f.name.eq_ignore_ascii_case(name))
        }
        _ => false,
    }
}

/// The name a HANA identifier resolves to: unquoted names are upper case.
fn resolved_name(identifier: &Identifier) -> String {
    if identifier.quoted {
        identifier.name.clone()
    } else {
        identifier.name.to_ascii_uppercase()
    }
}

/// HANA MEDIAN (and ROUND on PostgreSQL) map by the argument's static type. A MEDIAN or ROUND
/// argument that is a column the one derived table in FROM defines as a DOUBLE (e.g.
/// `TO_DOUBLE(x) AS y`) is wrapped in TO_DOUBLE, which keeps its value and shows the type
/// without column metadata.
pub(in crate::dialects) fn type_derived_doubles(mut expression: Expression) -> Expression {
    mark_derived_doubles(&mut expression);
    expression
}

fn mark_derived_doubles(expression: &mut Expression) {
    if let Expression::Select(select) = expression {
        let select: &mut Select = select;
        if let Some((alias, doubles)) = derived_doubles(select) {
            let scope = select
                .expressions
                .iter_mut()
                .chain(select.having.as_mut().map(|h| &mut h.this))
                .chain(
                    select
                        .order_by
                        .iter_mut()
                        .flat_map(|o| o.expressions.iter_mut().map(|o| &mut o.this)),
                );
            for node in scope {
                wrap_double_columns(node, alias.as_deref(), &doubles);
            }
        }
    }
    crate::ast_children::for_each_child_mut(expression, mark_derived_doubles);
}

/// The alias and the DOUBLE columns of the single derived table a SELECT reads.
fn derived_doubles(select: &Select) -> Option<(Option<String>, Vec<String>)> {
    let [Expression::Subquery(derived)] = select.from.as_ref()?.expressions.as_slice() else {
        return None;
    };
    let Expression::Select(inner) = &derived.this else {
        return None;
    };
    if !select.joins.is_empty() || !derived.column_aliases.is_empty() {
        return None;
    }
    let names: Vec<(String, bool)> = inner
        .expressions
        .iter()
        .filter_map(|projection| match projection {
            Expression::Alias(a) => Some((
                resolved_name(&a.alias),
                crate::generator::Generator::hana_static_double(&a.this),
            )),
            _ => None,
        })
        .collect();
    // A name given twice is ambiguous.
    let doubles: Vec<String> = names
        .iter()
        .filter(|(name, double)| *double && names.iter().filter(|(n, _)| n == name).count() == 1)
        .map(|(name, _)| name.clone())
        .collect();
    (!doubles.is_empty()).then(|| (derived.alias.as_ref().map(resolved_name), doubles))
}

fn wrap_double_columns(expression: &mut Expression, alias: Option<&str>, doubles: &[String]) {
    let argument = match expression {
        // Nested queries have their own FROM.
        Expression::Select(_)
        | Expression::Subquery(_)
        | Expression::Union(_)
        | Expression::Intersect(_)
        | Expression::Except(_) => return,
        Expression::AggregateFunction(f)
            if f.source_dialect == Some(DialectType::HANA)
                && f.name.eq_ignore_ascii_case("MEDIAN")
                && f.args.len() == 1 =>
        {
            f.args.first_mut()
        }
        Expression::Function(f)
            if f.source_dialect == Some(DialectType::HANA)
                && !f.quoted
                && f.name.eq_ignore_ascii_case("ROUND")
                && (1..=2).contains(&f.args.len()) =>
        {
            f.args.first_mut()
        }
        _ => None,
    };
    if let Some(argument) = argument {
        let derived = matches!(&*argument, Expression::Column(c)
            if doubles.contains(&resolved_name(&c.name))
                && c.table.as_ref().is_none_or(|t| Some(resolved_name(t).as_str()) == alias));
        if derived {
            let column = std::mem::replace(argument, Expression::Null(Null));
            let mut to_double = Function::new("TO_DOUBLE", vec![column]);
            to_double.source_dialect = Some(DialectType::HANA);
            *argument = Expression::Function(Box::new(to_double));
        }
    }
    crate::ast_children::for_each_child_mut(expression, |child| {
        wrap_double_columns(child, alias, doubles)
    });
}
