//! MPS files, free or fixed (names without spaces).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};

use crate::presolve::Arrays;

const INF: f64 = f64::INFINITY;

/// A file's model, its objective minimised: times `sign` it is the file's.
pub struct Mps {
    pub name: String,
    pub arrays: Arrays,
    pub columns: Vec<String>,
    /// -1 where the file maximises.
    pub sign: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Section {
    None,
    Sense,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
}

fn number(text: &str) -> Result<f64, String> {
    let value = match text.parse::<f64>() {
        Ok(v) if !v.is_nan() => v,
        // Fortran's exponents.
        _ => text
            .replace(['d', 'D'], "e")
            .parse::<f64>()
            .ok()
            .filter(|v| !v.is_nan())
            .ok_or_else(|| format!("{text:?} is not a number"))?,
    };
    Ok(if value.abs() >= 1e20 { value.signum() * INF } else { value })
}

fn finite(text: &str) -> Result<f64, String> {
    number(text)?.is_finite().then(|| number(text)).unwrap_or(Err(format!("{text:?} is infinite")))
}

#[derive(Default)]
struct Reader {
    name: String,
    maximise: bool,
    /// The objective's name, and the other free rows', which are dropped.
    objective: Option<String>,
    dropped: HashMap<String, ()>,
    rows: HashMap<String, usize>,
    kinds: Vec<u8>,
    rhs: Vec<f64>,
    ranges: Vec<Option<f64>>,
    offset: f64,
    columns: HashMap<String, usize>,
    names: Vec<String>,
    cost: Vec<f64>,
    integer: Vec<bool>,
    /// An integer column without a bound of its own is binary.
    plain: Vec<bool>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    entries: Vec<(usize, u32, f64)>,
    whole: bool,
}

enum Place {
    Objective,
    Dropped,
    Row(usize),
}

impl Reader {
    fn place(&self, row: &str) -> Result<Place, String> {
        if let Some(&i) = self.rows.get(row) {
            Ok(Place::Row(i))
        } else if self.objective.as_deref() == Some(row) {
            Ok(Place::Objective)
        } else if self.dropped.contains_key(row) {
            Ok(Place::Dropped)
        } else {
            Err(format!("there is no row {row:?}"))
        }
    }

    fn row(&mut self, parts: &[&str]) -> Result<(), String> {
        let [kind, name] = parts else { return Err("a row is a letter and a name".into()) };
        if self.place(name).is_ok() {
            return Err(format!("the row {name:?} comes twice"));
        }
        match kind.to_ascii_uppercase().as_str() {
            "N" if self.objective.is_none() => self.objective = Some(name.to_string()),
            "N" => {
                self.dropped.insert(name.to_string(), ());
            }
            kind @ ("E" | "L" | "G") => {
                self.rows.insert(name.to_string(), self.kinds.len());
                self.kinds.push(kind.as_bytes()[0]);
                self.rhs.push(0.0);
                self.ranges.push(None);
            }
            _ => return Err(format!("{kind:?} is no kind of row")),
        }
        Ok(())
    }

    fn column(&mut self, parts: &[&str]) -> Result<(), String> {
        if parts.len() >= 3 && parts[1] == "'MARKER'" {
            match parts[2] {
                "'INTORG'" => self.whole = true,
                "'INTEND'" => self.whole = false,
                other => return Err(format!("{other} is no marker")),
            }
            return Ok(());
        }
        if parts.len() < 3 || parts.len() % 2 == 0 {
            return Err("an entry is a column, a row and a number".into());
        }
        let j = match self.columns.get(parts[0]) {
            Some(&j) => j,
            None => {
                let j = self.names.len();
                self.columns.insert(parts[0].to_string(), j);
                self.names.push(parts[0].to_string());
                self.cost.push(0.0);
                self.integer.push(self.whole);
                self.plain.push(self.whole);
                self.lower.push(0.0);
                self.upper.push(INF);
                j
            }
        };
        for pair in parts[1..].chunks(2) {
            let value = finite(pair[1])?;
            match self.place(pair[0])? {
                Place::Objective => self.cost[j] += value,
                Place::Dropped => {}
                Place::Row(i) if value != 0.0 => self.entries.push((i, j as u32, value)),
                Place::Row(_) => {}
            }
        }
        Ok(())
    }

    /// The pairs of an RHS or RANGES line, whose set name can be missing.
    fn pairs<'a>(parts: &'a [&'a str]) -> impl Iterator<Item = (&'a str, &'a str)> {
        parts[parts.len() % 2..].chunks(2).map(|pair| (pair[0], pair[1]))
    }

    fn bound(&mut self, parts: &[&str]) -> Result<(), String> {
        let kind = parts[0].to_ascii_uppercase();
        let valued = matches!(kind.as_str(), "UP" | "LO" | "FX" | "UI" | "LI" | "SC" | "SI");
        if !valued && !matches!(kind.as_str(), "FR" | "MI" | "PL" | "BV") {
            return Err(format!("{kind:?} is no kind of bound"));
        }
        // kind, set (can be missing), column, value.
        let at = match (valued, parts.len()) {
            (true, 4) | (false, 4) => 2,
            (true, 3) => 1,
            (false, 3) if self.columns.contains_key(parts[2]) => 2,
            (false, 2 | 3) => 1,
            _ => return Err("a bound is a kind, a set, a column and a number".into()),
        };
        let j = *self.columns.get(parts[at]).ok_or_else(|| format!("there is no column {:?}", parts[at]))?;
        let value = if valued { number(parts[at + 1])? } else { 0.0 };
        self.plain[j] = false;
        match kind.as_str() {
            "UP" | "UI" => {
                self.upper[j] = value;
                if value < 0.0 && self.lower[j] == 0.0 {
                    self.lower[j] = -INF;
                }
            }
            "LO" | "LI" => self.lower[j] = value,
            "FX" => (self.lower[j], self.upper[j]) = (value, value),
            "FR" => (self.lower[j], self.upper[j]) = (-INF, INF),
            "MI" => self.lower[j] = -INF,
            "PL" => self.upper[j] = INF,
            "BV" => (self.lower[j], self.upper[j]) = (0.0, 1.0),
            _ => return Err("semicontinuous columns are not supported".into()),
        }
        self.integer[j] |= matches!(kind.as_str(), "BV" | "LI" | "UI");
        Ok(())
    }

    fn line(&mut self, section: Section, parts: &[&str]) -> Result<(), String> {
        match section {
            Section::None => return Err("data before the first section".into()),
            Section::Sense => self.maximise = sense(parts[0])?,
            Section::Rows => self.row(parts)?,
            Section::Columns => self.column(parts)?,
            Section::Rhs => {
                for (row, value) in Self::pairs(parts) {
                    let value = finite(value)?;
                    match self.place(row)? {
                        Place::Objective => self.offset = -value,
                        Place::Dropped => {}
                        Place::Row(i) => self.rhs[i] = value,
                    }
                }
            }
            Section::Ranges => {
                for (row, value) in Self::pairs(parts) {
                    if let Place::Row(i) = self.place(row)? {
                        self.ranges[i] = Some(finite(value)?);
                    }
                }
            }
            Section::Bounds => self.bound(parts)?,
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Mps, String> {
        let (m, n) = (self.kinds.len(), self.names.len());
        self.entries.sort_by_key(|&(i, j, _)| (i, j));
        if let Some(two) = self.entries.windows(2).find(|w| (w[0].0, w[0].1) == (w[1].0, w[1].1)) {
            return Err(format!("the column {:?} has two entries in a row", self.names[two[0].1 as usize]));
        }
        let mut ptr = vec![0; m + 1];
        for &(i, _, _) in &self.entries {
            ptr[i + 1] += 1;
        }
        for i in 0..m {
            ptr[i + 1] += ptr[i];
        }
        let (mut row_lower, mut row_upper) = (vec![-INF; m], vec![INF; m]);
        for i in 0..m {
            let (b, range) = (self.rhs[i], self.ranges[i]);
            (row_lower[i], row_upper[i]) = match self.kinds[i] {
                b'E' => match range {
                    Some(r) if r < 0.0 => (b + r, b),
                    r => (b, b + r.unwrap_or(0.0)),
                },
                b'L' => (range.map_or(-INF, |r| b - r.abs()), b),
                _ => (b, range.map_or(INF, |r| b + r.abs())),
            };
        }
        for j in (0..n).filter(|&j| self.plain[j]) {
            self.upper[j] = 1.0;
        }
        let sign = if self.maximise { -1.0 } else { 1.0 };
        Ok(Mps {
            name: self.name,
            columns: self.names,
            sign,
            arrays: Arrays {
                ptr,
                idx: self.entries.iter().map(|e| e.1).collect(),
                val: self.entries.iter().map(|e| e.2).collect(),
                row_lower,
                row_upper,
                lower: self.lower,
                upper: self.upper,
                cost: self.cost.iter().map(|c| sign * c).collect(),
                integer: self.integer,
                offset: sign * self.offset,
            },
        })
    }
}

/// Whether the word asks for a maximum.
fn sense(word: &str) -> Result<bool, String> {
    match word.to_ascii_uppercase().as_str() {
        "MAX" | "MAXIMIZE" | "MAXIMISE" => Ok(true),
        "MIN" | "MINIMIZE" | "MINIMISE" => Ok(false),
        _ => Err(format!("{word:?} is no objective sense")),
    }
}

/// Reads an MPS file. An error names the line.
pub fn read(source: impl Read) -> Result<Mps, String> {
    let mut reader = Reader::default();
    let mut section = Section::None;
    let mut ended = false;
    for (k, line) in BufReader::new(source).lines().enumerate() {
        let line = line.map_err(|e| format!("line {}: {e}", k + 1))?;
        if line.starts_with('*') || line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let done = if line.starts_with(|c: char| c.is_whitespace()) {
            reader.line(section, &parts)
        } else {
            let mut done = Ok(());
            section = match parts[0].to_ascii_uppercase().as_str() {
                "NAME" => {
                    reader.name = parts.get(1).unwrap_or(&"").to_string();
                    Section::None
                }
                "OBJSENSE" => {
                    if let Some(word) = parts.get(1) {
                        done = sense(word).map(|max| reader.maximise = max);
                    }
                    Section::Sense
                }
                "ROWS" => Section::Rows,
                "COLUMNS" => Section::Columns,
                "RHS" => Section::Rhs,
                "RANGES" => Section::Ranges,
                "BOUNDS" => Section::Bounds,
                "ENDATA" => {
                    ended = true;
                    break;
                }
                other => return Err(format!("line {}: the section {other} is not supported", k + 1)),
            };
            done
        };
        done.map_err(|e| format!("line {}: {e}", k + 1))?;
    }
    if !ended {
        return Err("the file ends before ENDATA".into());
    }
    reader.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: &str = "* a comment\nNAME small\nOBJSENSE\n    MAX\nROWS\n N obj\n N other\n L r1\n G r2\n E r3\n\
        COLUMNS\n M1 'MARKER' 'INTORG'\n x obj 1 r1 2\n x r2 1.5d0\n y obj 3 r3 1\n M2 'MARKER' 'INTEND'\n \
        z r1 1 other 9\nRHS\n rhs r1 8 r2 1\n r3 2\n rhs obj -5\nRANGES\n rng r1 3 r3 -1\nBOUNDS\n UP bnd y 7\n \
        FR bnd z\nENDATA\n";

    #[test]
    fn a_small_file() {
        let m = read(SMALL.as_bytes()).unwrap();
        let a = &m.arrays;
        assert_eq!((m.name.as_str(), m.sign, m.columns.len()), ("small", -1.0, 3));
        assert_eq!((a.cost.clone(), a.offset), (vec![-1.0, -3.0, -0.0], -5.0));
        assert_eq!((a.ptr.clone(), a.idx.clone()), (vec![0, 2, 3, 4], vec![0, 2, 0, 1]));
        assert_eq!(a.val, [2.0, 1.0, 1.5, 1.0]);
        assert_eq!((a.row_lower.clone(), a.row_upper.clone()), (vec![5.0, 1.0, 1.0], vec![8.0, INF, 2.0]));
        assert_eq!((a.lower.clone(), a.upper.clone()), (vec![0.0, 0.0, -INF], vec![1.0, 7.0, INF]));
        assert_eq!(a.integer, [true, true, false]);
    }

    #[test]
    fn errors_name_the_line() {
        let bad = SMALL.replace("x r2 1.5d0", "x r9 1.5d0");
        assert!(read(bad.as_bytes()).err().unwrap().starts_with("line 14: there is no row"));
        assert!(read("NAME a\nROWS\n N obj\n".as_bytes()).is_err());
    }
}
