//! A CSV table as the commands for measurements read it: the first row names the columns, `#` begins a comment.

/// The names of the columns and, for every row, its line in the file and its fields.
type Rows<'a> = (Vec<String>, Vec<(usize, Vec<&'a str>)>);

/// Split a table into named columns.
///
/// # Errors
/// No row at all, two columns of one name, and a row with another number of columns than the first, with its line.
pub(crate) fn rows(text: &str) -> Result<Rows<'_>, String> {
    let mut names: Vec<String> = Vec::new();
    let mut rows = Vec::new();
    for (at, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if names.is_empty() {
            names = fields.iter().map(|&name| name.to_owned()).collect();
            if let Some(twice) = (1..names.len()).find(|&k| names[..k].contains(&names[k])) {
                return Err(format!(
                    "line {}: two columns are called `{}`",
                    at + 1,
                    names[twice]
                ));
            }
        } else if fields.len() == names.len() {
            rows.push((at + 1, fields));
        } else {
            return Err(format!(
                "line {}: {} columns, but the first row names {}",
                at + 1,
                fields.len(),
                names.len()
            ));
        }
    }
    if names.is_empty() {
        return Err("it holds no row that names the columns".to_owned());
    }
    Ok((names, rows))
}

/// The finite number in a field.
///
/// # Errors
/// Anything else, with its line and column.
pub(crate) fn number(field: &str, name: &str, line: usize) -> Result<f64, String> {
    match field.parse::<f64>() {
        Ok(value) if value.is_finite() => {
            let significant = field.split(['e', 'E']).next().unwrap_or_default();
            if value == 0.0 && significant.bytes().any(|b| (b'1'..=b'9').contains(&b)) {
                return Err(format!(
                    "line {line}: `{field}` under `{name}` is too small to represent"
                ));
            }
            Ok(value)
        }
        _ => Err(format!(
            "line {line}: `{field}` under `{name}` is no number"
        )),
    }
}
