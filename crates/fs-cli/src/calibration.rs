//! How old a kitchen's calibration is when a result uses it.
//!
//! Only the operator knows when the kitchen last changed, so a missing date is
//! never filled in: a result says that none was stated, and how long ago the
//! kitchen was measured.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::json_read::JsonValue;
use crate::kitchen_coldwatch::{clock_s, utc_text};
use crate::push_json_string;

const DAY_S: i64 = 86_400;

/// A calibration, seen from the time a result is wanted for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CalibrationAge {
    as_of_s: i64,
    measured_s: i64,
    expiry: Option<(String, i64)>,
}

impl CalibrationAge {
    /// The kitchen was last measured at `measured_s` (seconds since 1970). The
    /// result is wanted for the request's `as_of_utc`, or for now.
    pub(crate) fn of(
        request: &JsonValue,
        measured_s: i64,
        expiry_utc: Option<&str>,
    ) -> Result<Self, String> {
        let time = |key: &str, text: &str| {
            clock_s(text).ok_or_else(|| format!("`{key}` must read YYYY-MM-DDTHH:MM:SSZ"))
        };
        let as_of_s = match request.get("as_of_utc") {
            Some(value) => time("as_of_utc", value.as_str().unwrap_or_default())?,
            None => SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok())
                .ok_or("this computer's clock is set before 1970; state `as_of_utc`")?,
        };
        if measured_s > as_of_s {
            return Err(format!(
                "the calibration is dated {}, after {}, the time the result is for; check the \
                 clock behind the readings, or state `as_of_utc`",
                utc_text(measured_s),
                utc_text(as_of_s)
            ));
        }
        let expiry = expiry_utc
            .map(|text| time("calibration_expiry_utc", text).map(|s| (text.to_owned(), s)))
            .transpose()?;
        Ok(Self {
            as_of_s,
            measured_s,
            expiry,
        })
    }

    /// The time the result is wanted for.
    pub(crate) fn as_of_utc(&self) -> String {
        utc_text(self.as_of_s)
    }

    /// Hours since the kitchen was last measured.
    pub(crate) fn hours(&self) -> f64 {
        (self.as_of_s - self.measured_s) as f64 / 3_600.0
    }

    /// Whether the result is wanted for a time after the stated expiry.
    pub(crate) fn expired(&self) -> bool {
        matches!(self.expiry, Some((_, expiry_s)) if self.as_of_s > expiry_s)
    }

    /// The age in one sentence.
    pub(crate) fn sentence(&self) -> String {
        let ago = |then: i64| match (self.as_of_s - then) / DAY_S {
            0 => "less than a day ago".to_owned(),
            1 => "1 day ago".to_owned(),
            days => format!("{days} days ago"),
        };
        let measured = ago(self.measured_s);
        match &self.expiry {
            None => format!("no expiry stated, calibrated {measured}"),
            Some((expiry, expiry_s)) if self.expired() => format!(
                "the calibration expired on {expiry}, {}; it was calibrated {measured}. Measure the \
                 kitchen again before relying on this",
                ago(*expiry_s)
            ),
            Some((expiry, _)) => format!("calibrated {measured}, valid until {expiry}"),
        }
    }

    /// Append `,"calibration":{...}` to a JSON object under construction.
    pub(crate) fn push_json(&self, out: &mut String) {
        out.push_str(",\"calibration\":{\"status\":");
        push_json_string(
            out,
            match &self.expiry {
                None => "no-expiry-stated",
                Some(_) if self.expired() => "expired",
                Some(_) => "in-force",
            },
        );
        out.push_str(",\"measured_utc\":");
        push_json_string(out, &utc_text(self.measured_s));
        out.push_str(",\"as_of_utc\":");
        push_json_string(out, &self.as_of_utc());
        out.push_str(",\"note\":");
        push_json_string(out, &self.sentence());
        out.push('}');
    }
}

/// The two dates a surrogate pack carries: when the kitchen was measured, and
/// when the pack stops answering. A pack is used long after this command has
/// ended, so both have to be stated, and one that has already expired is not
/// built.
pub(crate) fn pack_dates(request: &JsonValue) -> Result<(String, String, CalibrationAge), String> {
    let date = |key: &str, meaning: &str| {
        request.str_field(key).map(str::to_owned).ok_or_else(|| {
            format!("state `{key}` (YYYY-MM-DDTHH:MM:SSZ): {meaning}. No date is assumed for you")
        })
    };
    let measured = date("calibration_window_utc", "when the kitchen was measured")?;
    let expiry = date(
        "calibration_expiry_utc",
        "when the pack stops answering, because the kitchen may have changed by then",
    )?;
    for (key, value) in [
        ("calibration_window_utc", &measured),
        ("calibration_expiry_utc", &expiry),
    ] {
        fs_surrogate::quantized::validate_utc_timestamp(value)
            .map_err(|e| format!("invalid `{key}`: {e}"))?;
    }
    if expiry <= measured {
        return Err("`calibration_expiry_utc` must be after `calibration_window_utc`".to_owned());
    }
    let measured_s =
        clock_s(&measured).ok_or_else(|| "`calibration_window_utc` is not a date".to_owned())?;
    let age = CalibrationAge::of(request, measured_s, Some(&expiry))?;
    if age.expired() {
        return Err(format!(
            "{}. The pack would never answer. To repeat an old compile, state `as_of_utc`",
            age.sentence()
        ));
    }
    Ok((measured, expiry, age))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(text: &str) -> JsonValue {
        JsonValue::parse(text).expect("request")
    }

    #[test]
    fn a_calibration_tells_its_age_and_no_date_is_assumed() {
        let measured = clock_s("2026-12-01T00:00:00Z").expect("time");
        let asked = request(r#"{"as_of_utc":"2026-12-22T06:00:00Z"}"#);
        let says = |expiry| {
            let age = CalibrationAge::of(&asked, measured, expiry).expect("age");
            (age.expired(), age.sentence())
        };
        assert_eq!(
            says(None),
            (false, "no expiry stated, calibrated 21 days ago".into())
        );
        assert_eq!(
            says(Some("2026-12-31T00:00:00Z")),
            (
                false,
                "calibrated 21 days ago, valid until 2026-12-31T00:00:00Z".into()
            )
        );
        let (expired, words) = says(Some("2026-12-20T00:00:00Z"));
        assert!(expired);
        assert!(
            words.starts_with("the calibration expired on 2026-12-20T00:00:00Z, 2 days ago"),
            "{words}"
        );
        // A calibration from the future is a wrong clock.
        let early = request(r#"{"as_of_utc":"2026-11-30T00:00:00Z"}"#);
        assert!(CalibrationAge::of(&early, measured, None).is_err());
        // Without `as_of_utc` the age is read off this computer's clock.
        let now = CalibrationAge::of(&request("{}"), measured, None).expect("now");
        assert!(now.hours() > 0.0);
    }

    #[test]
    fn a_pack_needs_both_dates_and_is_not_built_after_its_expiry() {
        let refusal = |text: &str| pack_dates(&request(text)).expect_err("refused");
        assert!(refusal("{}").contains("calibration_window_utc"));
        let window = r#""calibration_window_utc":"2026-11-23T00:00:00Z""#;
        assert!(refusal(&format!("{{{window}}}")).contains("calibration_expiry_utc"));
        let dates = format!(r#"{window},"calibration_expiry_utc":"2026-12-23T00:00:00Z""#);
        let late = format!(r#"{{{dates},"as_of_utc":"2026-12-24T00:00:00Z"}}"#);
        assert!(refusal(&late).contains("expired on 2026-12-23"));
        let in_time = format!(r#"{{{dates},"as_of_utc":"2026-12-22T00:00:00Z"}}"#);
        let (_, _, age) = pack_dates(&request(&in_time)).expect("in time");
        assert_eq!(age.as_of_utc(), "2026-12-22T00:00:00Z");
    }
}
