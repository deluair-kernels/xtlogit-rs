use serde_json::Value;
use std::collections::HashSet;
use std::fs;

pub struct Table {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<f64>>,
}

pub fn id(v: f64) -> Result<u64, String> {
    if !(0.0..9_007_199_254_740_992.0).contains(&v) || v.fract() != 0.0 {
        return Err(format!("expected nonnegative exact integer ID, got {v}"));
    }
    Ok(v as u64)
}

fn number(s: &str) -> Result<Option<f64>, String> {
    let s = s.trim();
    if matches!(
        s.to_ascii_lowercase().as_str(),
        "" | "." | "nan" | "na" | "n/a" | "null"
    ) || (s.len() == 2 && s.starts_with('.') && s.as_bytes()[1].is_ascii_lowercase())
    {
        return Ok(None);
    }
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .map(Some)
        .ok_or_else(|| format!("invalid numeric field {s:?}"))
}

pub fn read(
    path: &str,
    keys: &[&str],
    xs: Option<&str>,
    intercept: bool,
    panel: bool,
) -> Result<Table, String> {
    let json = path.to_lowercase().ends_with(".json");
    let mut csv = if json {
        None
    } else {
        Some(
            csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_path(path)
                .map_err(|e| e.to_string())?,
        )
    };
    let objects: Vec<serde_json::Map<String, Value>> = if json {
        serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let names: Vec<String> = if let Some(r) = &mut csv {
        r.headers()
            .map_err(|e| e.to_string())?
            .iter()
            .map(String::from)
            .collect()
    } else {
        objects
            .iter()
            .flat_map(|o| o.keys().cloned())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    };
    if names.iter().any(String::is_empty)
        || names.iter().collect::<HashSet<_>>().len() != names.len()
    {
        return Err("empty or duplicate column name".into());
    }
    let mut selected = keys.to_vec();
    if panel && names.iter().any(|n| n == "cluster_id") {
        selected.push("cluster_id")
    }
    let k = selected.len();
    if let Some(list) = xs {
        selected.extend(list.split(',').map(str::trim))
    } else {
        for n in &names {
            if !selected.contains(&n.as_str()) && n != "cluster_id" {
                selected.push(n)
            }
        }
    }
    if selected.iter().collect::<HashSet<_>>().len() != selected.len() {
        return Err("overlapping column roles".into());
    }
    let indices = selected
        .iter()
        .map(|s| {
            names
                .iter()
                .position(|h| h == s)
                .ok_or_else(|| format!("missing column {s}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut headers = selected.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    if intercept {
        headers.insert(k, "_cons".into())
    }
    let mut rows = Vec::new();
    let mut dropped = 0;
    let mut add = |values: Vec<Option<f64>>| {
        if let Some(mut row) = values.into_iter().collect::<Option<Vec<_>>>() {
            if intercept {
                row.insert(k, 1.)
            }
            rows.push(row);
        } else {
            dropped += 1
        }
    };
    if let Some(mut reader) = csv {
        for (i, record) in reader.records().enumerate() {
            let record = record.map_err(|e| e.to_string())?;
            add(indices
                .iter()
                .map(|&j| {
                    number(&record[j]).map_err(|e| format!("record {}, {}: {e}", i + 1, names[j]))
                })
                .collect::<Result<_, _>>()?);
        }
    } else {
        for obj in objects {
            add(selected
                .iter()
                .map(|s| match obj.get(*s) {
                    None | Some(Value::Null) => Ok(None),
                    Some(Value::String(t)) => number(t),
                    Some(Value::Number(n)) => n
                        .as_f64()
                        .map(Some)
                        .ok_or_else(|| format!("invalid number in {s}")),
                    _ => Err(format!("invalid value in {s}")),
                })
                .collect::<Result<_, _>>()?);
        }
    }
    if dropped > 0 {
        eprintln!("Dropped {dropped} incomplete records")
    }
    if rows.is_empty() {
        return Err("no complete records".into());
    }
    Ok(Table { headers, rows })
}
