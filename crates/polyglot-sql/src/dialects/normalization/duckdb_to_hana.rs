//! DuckDB read by HANA: AST rewrites of DuckDB calls and operators into the HANA forms that
//! compute the same value.
//!
//! The rewrites are pure: they do not know operand types, so each one names the operands it is
//! valid for. A caller that pushes DuckDB statements down to HANA (sqlrender-rs) checks those
//! types first and runs this pass on what it accepted; [`crate::transpile`] from DuckDB to HANA
//! runs it as well. A construct with no line below is left as it is, and the HANA writer
//! rejects or writes it unchanged.
//!
//! Mapping (DuckDB → HANA):
//!
//! - `a ILIKE b` → `LOWER(a) LIKE LOWER(b)`; with `ESCAPE` or `ANY`/`ALL`: unsupported.
//! - `CAST(x AS VARCHAR | TEXT | STRING)`, any length (DuckDB ignores it) →
//!   `CAST(x AS NVARCHAR(5000))`.
//! - `CAST(x AS SMALLINT | INTEGER | BIGINT)` → the HANA type of that name, for an integer `x`
//!   (DuckDB rounds a fraction, HANA truncates it); `CAST(x AS TINYINT)`: unsupported (signed
//!   on DuckDB, unsigned on HANA).
//! - `a / b` → `CAST(a AS DOUBLE) / CAST(b AS DOUBLE)`: DuckDB's `/` divides as `DOUBLE` for
//!   integer, `DECIMAL` and `DOUBLE` operands (not for `FLOAT`, which stays `FLOAT`); an operand
//!   already cast to `DOUBLE` is kept. HANA fails on a zero divisor where DuckDB returns
//!   infinity or NaN.
//! - `date_trunc('year' | 'month' | 'day', d)` for a `DATE` `d` → `ADD_DAYS(d, 1 -
//!   DAYOFYEAR(d))`, `ADD_DAYS(d, 1 - DAYOFMONTH(d))`, `d` (DuckDB's value is that day at
//!   midnight, as a `TIMESTAMP`); other units: unsupported.
//! - `year(d)`, `month(d)` → `YEAR(d)`, `MONTH(d)`; `day(d)` → `DAYOFMONTH(d)`.
//! - `date_diff` / `datediff('day' | 'month' | 'year', a, b)` for `DATE`s `a`, `b` (DuckDB
//!   counts unit boundaries) → `DAYS_BETWEEN(a, b)`, `((YEAR(b) - YEAR(a)) * 12 + (MONTH(b) -
//!   MONTH(a)))`, `(YEAR(b) - YEAR(a))`; other units: unsupported.
//! - `substring(s, start[, length])` / `substr` → `SUBSTRING(s, start[, length])`, for a
//!   `start` of at least 1 and a `length` of at least 0 (DuckDB counts a `start` of 0 or less
//!   from before the string or from its end).
//! - `replace(s, a, b)` → `REPLACE(s, a, b)`, for a non-empty `a`.
//! - `count`, `sum`, `avg`, `min`, `max` → the HANA aggregates of those names, in upper case
//!   (result types and rounding are the caller's to check).
//! - `current_date`: unsupported (DuckDB's date is in the session's time zone, HANA's in the
//!   server's).
//!
//! Unchanged, as both read them alike: `||`, `LIKE`, `lower`, `upper`, `length`, `trim(s)`,
//! `coalesce`, `CASE`, `IN`, `EXISTS`, `BETWEEN`, `row_number() OVER (…)`, `LIMIT … OFFSET …`
//! and `CAST(x AS DOUBLE | DATE)`. `ORDER BY` without `NULLS FIRST`/`LAST` sorts `NULL` last
//! on DuckDB in both directions and first ascending on HANA: the caller writes the order.

use crate::error::{Error, Result};
use crate::expressions::{
    BinaryOp, Cast, DataType, Expression, Function, HanaDataType, LikeOp, Literal, UnaryFunc,
};

fn unsupported(feature: impl Into<String>) -> Error {
    Error::unsupported(feature, "hana")
}

fn hana_type(name: &str, parameters: Vec<u32>) -> DataType {
    DataType::Hana {
        hana_type: HanaDataType {
            name: name.to_string(),
            parameters,
        },
    }
}

fn cast(this: Expression, to: DataType) -> Expression {
    Expression::Cast(Box::new(Cast {
        this,
        to,
        trailing_comments: Vec::new(),
        double_colon_syntax: false,
        format: None,
        default: None,
        inferred_type: None,
    }))
}

fn call(name: &str, args: Vec<Expression>) -> Expression {
    Expression::Function(Box::new(Function::new(name, args)))
}

fn sub(left: Expression, right: Expression) -> Expression {
    Expression::Sub(Box::new(BinaryOp::new(left, right)))
}

fn paren(this: Expression) -> Expression {
    Expression::Paren(Box::new(crate::expressions::Paren {
        this,
        trailing_comments: Vec::new(),
    }))
}

fn lower(this: Expression) -> Expression {
    Expression::Lower(Box::new(UnaryFunc {
        this,
        original_name: None,
        inferred_type: None,
    }))
}

fn is_double_cast(e: &Expression) -> bool {
    matches!(e, Expression::Cast(c) if matches!(c.to, DataType::Double { .. }))
}

fn double(e: Expression) -> Expression {
    if is_double_cast(&e) {
        e
    } else {
        cast(
            e,
            DataType::Double {
                precision: None,
                scale: None,
            },
        )
    }
}

/// A string literal's text, lower case.
fn unit(e: &Expression) -> Option<String> {
    match e {
        Expression::Literal(l) => match l.as_ref() {
            Literal::String(s) => Some(s.to_ascii_lowercase()),
            _ => None,
        },
        _ => None,
    }
}

/// An integer literal's value.
fn integer(e: &Expression) -> Option<i64> {
    match e {
        Expression::Literal(l) => match l.as_ref() {
            Literal::Number(n) => n.parse().ok(),
            _ => None,
        },
        _ => None,
    }
}

/// Rewrites every node of `expr` (a DuckDB statement or expression) that the mapping in this
/// module's documentation covers into its HANA form.
pub(in crate::dialects) fn rewrite(expr: Expression) -> Result<Expression> {
    crate::traversal::transform_all(expr, &node)
}

fn node(e: Expression) -> Result<Expression> {
    match e {
        Expression::ILike(op) => {
            let LikeOp {
                left,
                right,
                escape,
                quantifier,
                ..
            } = *op;
            if escape.is_some() || quantifier.is_some() {
                return Err(unsupported("DuckDB ILIKE with ESCAPE or a quantifier"));
            }
            Ok(Expression::Like(Box::new(LikeOp {
                left: lower(left),
                right: lower(right),
                escape: None,
                quantifier: None,
                inferred_type: None,
            })))
        }
        Expression::Cast(mut c) => {
            if c.format.is_some() || c.default.is_some() {
                return Err(unsupported("DuckDB CAST with a format or default"));
            }
            let to = match &c.to {
                DataType::VarChar { .. } | DataType::Text | DataType::String { .. } => {
                    Some(hana_type("NVARCHAR", vec![5000]))
                }
                DataType::SmallInt { .. } => Some(hana_type("SMALLINT", Vec::new())),
                DataType::Int { .. } => Some(hana_type("INTEGER", Vec::new())),
                DataType::BigInt { .. } => Some(hana_type("BIGINT", Vec::new())),
                DataType::TinyInt { .. } => {
                    return Err(unsupported("DuckDB CAST to TINYINT (unsigned on HANA)"))
                }
                _ => None,
            };
            if let Some(to) = to {
                c.to = to;
            }
            c.double_colon_syntax = false;
            Ok(Expression::Cast(c))
        }
        Expression::Div(op) => {
            let BinaryOp { left, right, .. } = *op;
            Ok(Expression::Div(Box::new(BinaryOp::new(
                double(left),
                double(right),
            ))))
        }
        Expression::Day(f) => Ok(call("DAYOFMONTH", vec![f.this])),
        Expression::Substring(s) => {
            if s.from_for_syntax {
                return Err(unsupported("DuckDB SUBSTRING FROM … FOR …"));
            }
            if !integer(&s.start).is_some_and(|n| n >= 1)
                || s.length
                    .as_ref()
                    .is_some_and(|l| !integer(l).is_some_and(|n| n >= 0))
            {
                return Err(unsupported(
                    "DuckDB substring other than a start of at least 1 and a length of at least 0",
                ));
            }
            let mut args = vec![s.this, s.start];
            args.extend(s.length);
            Ok(call("SUBSTRING", args))
        }
        Expression::Count(mut c) => {
            c.original_name = None;
            Ok(Expression::Count(c))
        }
        Expression::Sum(mut a) => {
            a.name = Some("SUM".to_string());
            Ok(Expression::Sum(a))
        }
        Expression::Avg(mut a) => {
            a.name = Some("AVG".to_string());
            Ok(Expression::Avg(a))
        }
        Expression::Min(mut a) => {
            a.name = Some("MIN".to_string());
            Ok(Expression::Min(a))
        }
        Expression::Max(mut a) => {
            a.name = Some("MAX".to_string());
            Ok(Expression::Max(a))
        }
        Expression::Function(f) if f.qualified_name.is_empty() && !f.quoted => function(*f),
        other => Ok(other),
    }
}

fn function(f: Function) -> Result<Expression> {
    let name = f.name.to_ascii_lowercase();
    let mut args = f.args;
    match (name.as_str(), args.len()) {
        ("date_trunc" | "datetrunc", 2) => {
            let d = args.pop().expect("two arguments");
            let day_of = match unit(&args[0]).as_deref() {
                Some("year") => "DAYOFYEAR",
                Some("month") => "DAYOFMONTH",
                Some("day") => return Ok(d),
                _ => {
                    return Err(unsupported(
                        "DuckDB date_trunc unit other than year, month, day",
                    ))
                }
            };
            let back = sub(Expression::number(1), call(day_of, vec![d.clone()]));
            Ok(call("ADD_DAYS", vec![d, back]))
        }
        ("date_diff" | "datediff", 3) => {
            let b = args.pop().expect("three arguments");
            let a = args.pop().expect("three arguments");
            let year = |d: &Expression| call("YEAR", vec![d.clone()]);
            let month = |d: &Expression| call("MONTH", vec![d.clone()]);
            match unit(&args[0]).as_deref() {
                Some("day") => Ok(call("DAYS_BETWEEN", vec![a, b])),
                Some("month") => Ok(paren(Expression::Add(Box::new(BinaryOp::new(
                    Expression::Mul(Box::new(BinaryOp::new(
                        paren(sub(year(&b), year(&a))),
                        Expression::number(12),
                    ))),
                    paren(sub(month(&b), month(&a))),
                ))))),
                Some("year") => Ok(paren(sub(year(&b), year(&a)))),
                _ => Err(unsupported(
                    "DuckDB date_diff unit other than day, month, year",
                )),
            }
        }
        ("replace", 3) => {
            if !unit(&args[1]).is_some_and(|s| !s.is_empty()) {
                return Err(unsupported(
                    "DuckDB replace of other than a non-empty literal",
                ));
            }
            Ok(call("REPLACE", args))
        }
        ("current_date", 0) => Err(unsupported(
            "DuckDB current_date (session time zone, unknown to HANA)",
        )),
        _ => Ok(Expression::Function(Box::new(Function { args, ..f }))),
    }
}
