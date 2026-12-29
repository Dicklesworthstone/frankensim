//! Words, numbers and units of one line: `4, 6 mm thick, 20 mm high` is three phrases.

/// What a number measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Count,
    Percent,
    Length,
    Area,
    Power,
    Temperature,
    Flow,
    Pressure,
    Film,
    Conductivity,
    Resistance,
    AreaResistance,
    Force,
    Money,
    PerKwh,
    PerKw,
    PerTherm,
}

impl Kind {
    /// The kind in words, with units a reader can write.
    pub(super) const fn says(self) -> &'static str {
        match self {
            Self::Count => "a plain number",
            Self::Percent => "a percentage, such as `70 %`",
            Self::Length => "a length, such as `80 mm`",
            Self::Area => "an area, such as `1 cm2`",
            Self::Power => "a power, such as `3 W`",
            Self::Temperature => "a temperature, such as `20 C`",
            Self::Flow => "an air flow, such as `2 L/s`",
            Self::Pressure => "a pressure, such as `42 Pa`",
            Self::Film => "a heat transfer coefficient, such as `25 W/m2K`",
            Self::Conductivity => "a thermal conductivity, such as `0.72 W/(m K)`",
            Self::Resistance => "a thermal resistance, such as `0.4 K/W`",
            Self::AreaResistance => "the thermal resistance of an area, such as `0.7 cm2K/W`",
            Self::Force => "a force, such as `500 N`",
            Self::Money => "an amount, such as `4000 $`",
            Self::PerKwh => "a price of electricity, such as `0.14 $/kWh`",
            Self::PerKw => "a price of the highest load, such as `18 $/kW`",
            Self::PerTherm => "a price of gas, such as `1.35 $/therm`",
        }
    }
}

/// `(spelling, kind, SI value of one unit, SI value of zero)`.
const UNITS: &[(&str, Kind, f64, f64)] = &[
    ("mm", Kind::Length, 1e-3, 0.0),
    ("cm", Kind::Length, 1e-2, 0.0),
    ("m", Kind::Length, 1.0, 0.0),
    ("um", Kind::Length, 1e-6, 0.0),
    ("µm", Kind::Length, 1e-6, 0.0),
    ("in", Kind::Length, 0.0254, 0.0),
    ("inch", Kind::Length, 0.0254, 0.0),
    ("inches", Kind::Length, 0.0254, 0.0),
    ("mm2", Kind::Area, 1e-6, 0.0),
    ("mm²", Kind::Area, 1e-6, 0.0),
    ("cm2", Kind::Area, 1e-4, 0.0),
    ("cm²", Kind::Area, 1e-4, 0.0),
    ("m2", Kind::Area, 1.0, 0.0),
    ("m²", Kind::Area, 1.0, 0.0),
    ("mW", Kind::Power, 1e-3, 0.0),
    ("W", Kind::Power, 1.0, 0.0),
    ("kW", Kind::Power, 1e3, 0.0),
    ("C", Kind::Temperature, 1.0, 273.15),
    ("°C", Kind::Temperature, 1.0, 273.15),
    ("K", Kind::Temperature, 1.0, 0.0),
    ("F", Kind::Temperature, 5.0 / 9.0, 459.67 * 5.0 / 9.0),
    ("°F", Kind::Temperature, 5.0 / 9.0, 459.67 * 5.0 / 9.0),
    ("L/s", Kind::Flow, 1e-3, 0.0),
    ("l/s", Kind::Flow, 1e-3, 0.0),
    ("L/min", Kind::Flow, 1e-3 / 60.0, 0.0),
    ("l/min", Kind::Flow, 1e-3 / 60.0, 0.0),
    ("m3/s", Kind::Flow, 1.0, 0.0),
    ("m³/s", Kind::Flow, 1.0, 0.0),
    ("m3/h", Kind::Flow, 1.0 / 3600.0, 0.0),
    ("m³/h", Kind::Flow, 1.0 / 3600.0, 0.0),
    ("cfm", Kind::Flow, 4.719_474_432e-4, 0.0),
    ("CFM", Kind::Flow, 4.719_474_432e-4, 0.0),
    ("Pa", Kind::Pressure, 1.0, 0.0),
    ("hPa", Kind::Pressure, 100.0, 0.0),
    ("mbar", Kind::Pressure, 100.0, 0.0),
    ("kPa", Kind::Pressure, 1e3, 0.0),
    ("MPa", Kind::Pressure, 1e6, 0.0),
    ("GPa", Kind::Pressure, 1e9, 0.0),
    ("mmH2O", Kind::Pressure, 9.806_65, 0.0),
    ("inH2O", Kind::Pressure, 249.088_91, 0.0),
    ("W/m2K", Kind::Film, 1.0, 0.0),
    ("W/m²K", Kind::Film, 1.0, 0.0),
    ("W/m2/K", Kind::Film, 1.0, 0.0),
    ("W/(m2K)", Kind::Film, 1.0, 0.0),
    ("W/(m2 K)", Kind::Film, 1.0, 0.0),
    ("W/(m²K)", Kind::Film, 1.0, 0.0),
    ("W/(m² K)", Kind::Film, 1.0, 0.0),
    ("W/m2 K", Kind::Film, 1.0, 0.0),
    ("W/m² K", Kind::Film, 1.0, 0.0),
    ("W/m2-K", Kind::Film, 1.0, 0.0),
    ("W/m²-K", Kind::Film, 1.0, 0.0),
    ("W/(m2*K)", Kind::Film, 1.0, 0.0),
    ("W/(m2·K)", Kind::Film, 1.0, 0.0),
    ("W/(m²·K)", Kind::Film, 1.0, 0.0),
    ("W/m^2K", Kind::Film, 1.0, 0.0),
    ("W/m^2 K", Kind::Film, 1.0, 0.0),
    ("W/m^2-K", Kind::Film, 1.0, 0.0),
    ("W/m^2/K", Kind::Film, 1.0, 0.0),
    ("W/(m^2K)", Kind::Film, 1.0, 0.0),
    ("W/(m^2 K)", Kind::Film, 1.0, 0.0),
    ("W/(m^2*K)", Kind::Film, 1.0, 0.0),
    ("W/(m K)", Kind::Conductivity, 1.0, 0.0),
    ("W/(mK)", Kind::Conductivity, 1.0, 0.0),
    ("W/(m*K)", Kind::Conductivity, 1.0, 0.0),
    ("W/(m·K)", Kind::Conductivity, 1.0, 0.0),
    ("W/m/K", Kind::Conductivity, 1.0, 0.0),
    ("W/m K", Kind::Conductivity, 1.0, 0.0),
    ("W/m-K", Kind::Conductivity, 1.0, 0.0),
    ("W/mK", Kind::Conductivity, 1.0, 0.0),
    ("mW/(m K)", Kind::Conductivity, 1e-3, 0.0),
    ("mW/mK", Kind::Conductivity, 1e-3, 0.0),
    // With the International Table Btu of 1055.055 852 62 J.
    ("Btu/(h ft F)", Kind::Conductivity, 1.730_734_666, 0.0),
    ("BTU/(h ft F)", Kind::Conductivity, 1.730_734_666, 0.0),
    ("Btu in/(h ft2 F)", Kind::Conductivity, 0.144_227_889, 0.0),
    ("BTU in/(h ft2 F)", Kind::Conductivity, 0.144_227_889, 0.0),
    ("K/W", Kind::Resistance, 1.0, 0.0),
    ("C/W", Kind::Resistance, 1.0, 0.0),
    ("°C/W", Kind::Resistance, 1.0, 0.0),
    ("m2K/W", Kind::AreaResistance, 1.0, 0.0),
    ("m2 K/W", Kind::AreaResistance, 1.0, 0.0),
    ("m²K/W", Kind::AreaResistance, 1.0, 0.0),
    ("m² K/W", Kind::AreaResistance, 1.0, 0.0),
    ("cm2K/W", Kind::AreaResistance, 1e-4, 0.0),
    ("cm2 K/W", Kind::AreaResistance, 1e-4, 0.0),
    ("cm²K/W", Kind::AreaResistance, 1e-4, 0.0),
    ("cm² K/W", Kind::AreaResistance, 1e-4, 0.0),
    ("K cm2/W", Kind::AreaResistance, 1e-4, 0.0),
    ("K cm²/W", Kind::AreaResistance, 1e-4, 0.0),
    ("K·cm²/W", Kind::AreaResistance, 1e-4, 0.0),
    ("C cm2/W", Kind::AreaResistance, 1e-4, 0.0),
    ("°C cm²/W", Kind::AreaResistance, 1e-4, 0.0),
    ("°C·cm²/W", Kind::AreaResistance, 1e-4, 0.0),
    ("°C-cm²/W", Kind::AreaResistance, 1e-4, 0.0),
    ("mm2K/W", Kind::AreaResistance, 1e-6, 0.0),
    ("mm2 K/W", Kind::AreaResistance, 1e-6, 0.0),
    ("mm²K/W", Kind::AreaResistance, 1e-6, 0.0),
    ("mm² K/W", Kind::AreaResistance, 1e-6, 0.0),
    ("K mm2/W", Kind::AreaResistance, 1e-6, 0.0),
    ("K mm²/W", Kind::AreaResistance, 1e-6, 0.0),
    ("K·mm²/W", Kind::AreaResistance, 1e-6, 0.0),
    ("C in2/W", Kind::AreaResistance, 6.4516e-4, 0.0),
    ("C-in2/W", Kind::AreaResistance, 6.4516e-4, 0.0),
    ("°C in²/W", Kind::AreaResistance, 6.4516e-4, 0.0),
    ("°C·in²/W", Kind::AreaResistance, 6.4516e-4, 0.0),
    ("°C-in²/W", Kind::AreaResistance, 6.4516e-4, 0.0),
    ("N", Kind::Force, 1.0, 0.0),
    ("kN", Kind::Force, 1e3, 0.0),
    ("%", Kind::Percent, 0.01, 0.0),
    ("$", Kind::Money, 1.0, 0.0),
    ("$/kWh", Kind::PerKwh, 1.0, 0.0),
    ("$/kW", Kind::PerKw, 1.0, 0.0),
    ("$/therm", Kind::PerTherm, 1.0, 0.0),
];

/// A number with its unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Number {
    pub(super) kind: Kind,
    raw: f64,
    unit: f64,
    zero: f64,
}

impl Number {
    /// In SI units; a temperature in kelvin.
    pub(super) fn si(self) -> f64 {
        // One division instead of a product keeps `6 mm` the double nearest to 0.006.
        let inverse = 1.0 / self.unit;
        let scaled = if inverse >= 10.0 && (inverse - inverse.round()).abs() < 1e-6 * inverse {
            self.raw / inverse.round()
        } else {
            self.raw * self.unit
        };
        if self.zero == 0.0 {
            scaled
        } else {
            // `20 C` is 293.15 K, not 293.15000000000003 K.
            ((scaled + self.zero) * 1e9).round() / 1e9
        }
    }

    /// A temperature difference: `5 C` is 5 K.
    pub(super) fn difference(self) -> f64 {
        self.raw * self.unit
    }
}

/// The numbers and the lower-case words between two commas.
#[derive(Debug, Clone, PartialEq, Default)]
pub(super) struct Phrase {
    pub(super) numbers: Vec<Number>,
    pub(super) words: Vec<String>,
    pub(super) text: String,
}

impl Phrase {
    /// Match the whole label. "no fan" is not a request for a fan.
    pub(super) fn labelled(&self, choices: &[&str]) -> bool {
        choices.iter().any(|label| {
            self.words
                .iter()
                .map(String::as_str)
                .eq(label.split_whitespace())
        })
    }

    /// Separators survive when each dimension has its own unit.
    pub(super) fn dimensions<const N: usize>(&self) -> Option<[f64; N]> {
        if self.words.len() >= N
            || !self
                .words
                .iter()
                .all(|w| matches!(w.as_str(), "x" | "×" | "by"))
        {
            return None;
        }
        self.all(Kind::Length)
    }

    pub(super) fn says(&self, word: &str) -> bool {
        self.words.iter().any(|w| w == word)
    }

    /// The one number of this phrase, when it is of this kind.
    pub(super) fn one(&self, kind: Kind) -> Option<Number> {
        match self.numbers.as_slice() {
            [number] if number.kind == kind => Some(*number),
            _ => None,
        }
    }

    /// `N` numbers of one kind: `80 x 60 x 5 mm`.
    pub(super) fn all<const N: usize>(&self, kind: Kind) -> Option<[f64; N]> {
        let same = self.numbers.iter().all(|number| number.kind == kind);
        let values: Vec<f64> = self.numbers.iter().map(|number| number.si()).collect();
        if same { values.try_into().ok() } else { None }
    }
}

/// Split a line at its commas and read each part.
///
/// # Errors
/// A number that is not one, or a unit that no phrase uses, in words.
pub(super) fn phrases(text: &str) -> Result<Vec<Phrase>, String> {
    text.split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(phrase)
        .collect()
}

fn phrase(text: &str) -> Result<Phrase, String> {
    let mut found = Phrase {
        text: text.to_owned(),
        ..Phrase::default()
    };
    // Numbers still without a unit: in `80 x 60 x 5 mm` the unit comes last.
    let mut bare: Vec<f64> = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        if first.is_whitespace() || matches!(first, '(' | ')' | ':' | ';') {
            rest = &rest[first.len_utf8()..];
            continue;
        }
        if first.is_ascii_digit() || matches!(first, '.' | '+' | '-') {
            let end = number_end(rest);
            let raw: f64 = rest[..end]
                .parse()
                .map_err(|_| format!("`{}` is not a number", word(rest)))?;
            rest = rest[end..].trim_start();
            let Some((spelling, kind, unit, zero)) = unit_at(rest) else {
                // `x`, `by` and `to` go on to the next number; anything else ends a plain number.
                let joins = matches!(word(rest).to_lowercase().as_str(), "x" | "×" | "by" | "to")
                    || rest
                        .strip_prefix(['x', '×'])
                        .is_some_and(|next| next.starts_with(|c: char| c.is_ascii_digit()));
                if joins {
                    bare.push(raw);
                } else {
                    if !bare.is_empty() {
                        return Err(format!(
                            "`{text}` has no unit; write for example `{text} mm`"
                        ));
                    }
                    let glued = rest.len() < text.len()
                        && text[..text.len() - rest.len()].ends_with(|c: char| c.is_ascii_digit())
                        && rest.starts_with(char::is_alphabetic);
                    if glued {
                        return Err(format!(
                            "this program does not know the unit `{}`",
                            word(rest)
                        ));
                    }
                    found.numbers.push(Number {
                        kind: Kind::Count,
                        raw,
                        unit: 1.0,
                        zero: 0.0,
                    });
                }
                continue;
            };
            rest = &rest[spelling.len()..];
            for raw in bare.drain(..).chain([raw]) {
                found.numbers.push(Number {
                    kind,
                    raw,
                    unit,
                    zero,
                });
            }
            continue;
        }
        let end = if matches!(first, '×') {
            first.len_utf8()
        } else {
            word(rest).len().max(first.len_utf8())
        };
        let said = rest[..end].to_lowercase();
        // `x60` without a blank: the number is read next.
        if let Some(next) = rest.strip_prefix(['x', '×'])
            && next.starts_with(|c: char| c.is_ascii_digit())
        {
            rest = next;
            continue;
        }
        rest = &rest[end..];
        if !matches!(said.as_str(), "x" | "×" | "by") || bare.is_empty() {
            found.words.push(said);
        }
    }
    if bare.is_empty() {
        Ok(found)
    } else {
        Err(format!("`{text}` breaks off after a number"))
    }
}

/// The length of the number that `text` starts with.
fn number_end(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut end = usize::from(matches!(bytes[0], b'+' | b'-'));
    while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'.') {
        end += 1;
    }
    // An exponent only with digits behind it: `3 e` is a number and a word.
    if end < bytes.len() && matches!(bytes[end], b'e' | b'E') {
        let sign = usize::from(matches!(bytes.get(end + 1), Some(b'+' | b'-')));
        let digits = bytes[end + 1 + sign..]
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if digits > 0 {
            end += 1 + sign + digits;
        }
    }
    end
}

/// The characters up to a blank or a bracket.
fn word(text: &str) -> &str {
    let end = text
        .find(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | ':' | ';'))
        .unwrap_or(text.len());
    &text[..end]
}

/// The longest unit that `text` starts with and that ends there.
fn unit_at(text: &str) -> Option<(&'static str, Kind, f64, f64)> {
    UNITS
        .iter()
        .filter(|(spelling, ..)| {
            text.strip_prefix(spelling).is_some_and(|rest| {
                !rest.starts_with(|c: char| c.is_alphanumeric() || matches!(c, '/' | '²' | '³'))
            })
        })
        .max_by_key(|(spelling, ..)| spelling.len())
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Phrase {
        phrases(text).expect(text).remove(0)
    }

    #[test]
    fn units_become_si_and_the_last_unit_serves_the_whole_size() {
        assert_eq!(
            read("80 x 60 x 5 mm").all(Kind::Length),
            Some([0.08, 0.06, 0.005])
        );
        assert_eq!(
            read("80x60x5mm").all(Kind::Length),
            Some([0.08, 0.06, 0.005])
        );
        assert_eq!(
            read("80 mm x 6 cm by 0.005 m").all(Kind::Length),
            Some([0.08, 0.06, 0.005])
        );
        assert_eq!(read("20 C").one(Kind::Temperature).unwrap().si(), 293.15);
        assert_eq!(read("68 F").one(Kind::Temperature).unwrap().si(), 293.15);
        assert_eq!(
            read("5 C to spare")
                .one(Kind::Temperature)
                .unwrap()
                .difference(),
            5.0
        );
        assert_eq!(read("fan 2 L/s").one(Kind::Flow).unwrap().si(), 0.002);
        for film in [
            "25 W/(m2 K)",
            "25 W/m2K",
            "25 W/m² K",
            "25 W/m^2-K",
            "25 W/(m^2 K)",
            "25 W/(m^2*K)",
        ] {
            assert_eq!(read(film).one(Kind::Film).expect(film).si(), 25.0, "{film}");
        }
        for brick in [
            "0.72 W/(m K)",
            "0.72 W/mK",
            "0.72 W/m/K",
            "0.72 W/m K",
            "720 mW/(m K)",
        ] {
            let read = read(brick).one(Kind::Conductivity).expect(brick).si();
            assert!((read - 0.72).abs() < 1e-15, "{brick}: {read}");
        }
        for paste in [
            "70 mm2K/W",
            "0.7 cm2 K/W",
            "0.7 °C·cm²/W",
            "7e-5 m2K/W",
            "70 K mm2/W",
        ] {
            let read = read(paste).one(Kind::AreaResistance).expect(paste).si();
            assert!((read - 7e-5).abs() < 1e-18, "{paste}: {read}");
        }
        // The square inch of a data sheet, and a temperature that is none.
        let pad = read("0.1 C in2/W").one(Kind::AreaResistance).unwrap();
        assert!((pad.si() - 6.4516e-5).abs() < 1e-18);
        assert_eq!(read("0.4 C/W").one(Kind::Resistance).unwrap().si(), 0.4);
        // 5 Btu in/(h ft2 F) is what tables give for common brick.
        let brick = read("5 Btu in/(h ft2 F)").one(Kind::Conductivity).unwrap();
        assert!((brick.si() - 0.7211).abs() < 1e-4);
        assert_eq!(
            read("20 to 40 C").all(Kind::Temperature),
            Some([293.15, 313.15])
        );
        assert_eq!(read("70 %").one(Kind::Percent).unwrap().si(), 0.7);
        assert_eq!(read("3e-1 W").one(Kind::Power).unwrap().si(), 0.3);
    }

    #[test]
    fn words_and_plain_numbers_stay_apart() {
        let line = phrases("4, 6 mm thick, 20 mm high").unwrap();
        assert_eq!(line.len(), 3);
        assert_eq!(line[0].one(Kind::Count).unwrap().si(), 4.0);
        assert!(line[1].says("thick") && line[2].says("high"));
        assert!(read("3 W in the metal").says("in"));
        assert_eq!(read("0.5 in").one(Kind::Length).unwrap().si(), 0.0127);
    }

    #[test]
    fn what_cannot_be_read_is_named() {
        assert!(phrases("80 x 60 x 5").unwrap_err().contains("no unit"));
        assert!(phrases("3 Watt").is_ok_and(|p| p[0].one(Kind::Count).is_some()));
        assert!(phrases("3parsec").unwrap_err().contains("`parsec`"));
        assert!(phrases("1.2.3 mm").unwrap_err().contains("not a number"));
        assert!(phrases("20 x").unwrap_err().contains("breaks off"));
    }
}
