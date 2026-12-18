//! DuckDB read by HANA: the AST rewrites of `dialects::duckdb_to_hana`, and `transpile` from
//! DuckDB to HANA, which applies them.

#![cfg(all(feature = "dialect-duckdb", feature = "dialect-hana"))]

use polyglot_sql::dialects::{duckdb_to_hana, Dialect, DialectType};

fn rewrite(sql: &str) -> polyglot_sql::Result<String> {
    let mut statements = Dialect::get(DialectType::DuckDB).parse(sql)?;
    assert_eq!(statements.len(), 1, "{sql}");
    let statement = duckdb_to_hana(statements.remove(0))?;
    Dialect::get(DialectType::HANA).generate(&statement)
}

fn hana(sql: &str) -> String {
    rewrite(sql).unwrap_or_else(|e| panic!("{sql}: {e}"))
}

#[test]
fn calls_and_operators_take_their_hana_forms() {
    for (duckdb, expected) in [
        (
            "SELECT a ILIKE b, a NOT ILIKE 'x%' FROM t",
            "SELECT LOWER(a) LIKE LOWER(b), LOWER(a) NOT LIKE LOWER('x%') FROM t",
        ),
        (
            "SELECT CAST(x AS VARCHAR), x::TEXT, CAST(x AS VARCHAR(3)) FROM t",
            "SELECT CAST(x AS NVARCHAR(5000)), CAST(x AS NVARCHAR(5000)), CAST(x AS NVARCHAR(5000)) FROM t",
        ),
        (
            "SELECT x::INTEGER, CAST(x AS BIGINT), CAST(x AS SMALLINT), CAST(x AS DOUBLE), CAST(x AS DATE) FROM t",
            "SELECT CAST(x AS INTEGER), CAST(x AS BIGINT), CAST(x AS SMALLINT), CAST(x AS DOUBLE), CAST(x AS DATE) FROM t",
        ),
        (
            "SELECT a / b, CAST(a AS DOUBLE) / 2 FROM t",
            "SELECT CAST(a AS DOUBLE) / CAST(b AS DOUBLE), CAST(a AS DOUBLE) / CAST(2 AS DOUBLE) FROM t",
        ),
        (
            "SELECT date_trunc('year', d), date_trunc('MONTH', d), date_trunc('day', d) FROM t",
            "SELECT ADD_DAYS(d, 1 - DAYOFYEAR(d)), ADD_DAYS(d, 1 - DAYOFMONTH(d)), d FROM t",
        ),
        (
            "SELECT year(d), month(d), day(d) FROM t",
            "SELECT YEAR(d), MONTH(d), DAYOFMONTH(d) FROM t",
        ),
        (
            "SELECT date_diff('day', a, b), datediff('month', a, b), date_diff('year', a, b) FROM t",
            "SELECT DAYS_BETWEEN(a, b), ((YEAR(b) - YEAR(a)) * 12 + (MONTH(b) - MONTH(a))), (YEAR(b) - YEAR(a)) FROM t",
        ),
        (
            "SELECT substring(a, 2, 3), substr(a, 1), replace(a, 'x', 'y') FROM t",
            "SELECT SUBSTRING(a, 2, 3), SUBSTRING(a, 1), REPLACE(a, 'x', 'y') FROM t",
        ),
        (
            "SELECT count(*), count(DISTINCT x), sum(x), avg(x), min(x), max(x) FROM t",
            "SELECT COUNT(*), COUNT(DISTINCT x), SUM(x), AVG(x), MIN(x), MAX(x) FROM t",
        ),
        (
            "SELECT a || b, lower(a), upper(a), length(a), trim(a), coalesce(a, b) FROM t",
            "SELECT a || b, LOWER(a), UPPER(a), LENGTH(a), TRIM(a), COALESCE(a, b) FROM t",
        ),
    ] {
        assert_eq!(hana(duckdb), expected, "{duckdb}");
    }
}

#[test]
fn unmapped_forms_are_unsupported() {
    for sql in [
        "SELECT a ILIKE b ESCAPE '!' FROM t",
        "SELECT CAST(x AS TINYINT) FROM t",
        "SELECT date_trunc('week', d) FROM t",
        "SELECT date_trunc(u, d) FROM t",
        "SELECT date_diff('hour', a, b) FROM t",
        "SELECT substring(a, 0, 2) FROM t",
        "SELECT substring(a, 1, n) FROM t",
        "SELECT replace(a, '', 'y') FROM t",
        "SELECT replace(a, b, 'y') FROM t",
        "SELECT current_date",
    ] {
        assert!(
            matches!(rewrite(sql), Err(polyglot_sql::Error::Unsupported { .. })),
            "{sql}: {:?}",
            rewrite(sql)
        );
    }
}

#[test]
fn transpile_applies_the_mapping() {
    let out = polyglot_sql::transpile(
        "SELECT a ILIKE 'x%', a / b, date_diff('day', a, b) FROM t",
        DialectType::DuckDB,
        DialectType::HANA,
    )
    .unwrap();
    assert_eq!(
        out,
        ["SELECT LOWER(a) LIKE LOWER('x%'), CAST(a AS DOUBLE) / CAST(b AS DOUBLE), DAYS_BETWEEN(a, b) FROM t"]
    );
}
