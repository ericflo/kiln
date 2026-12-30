//! UTC timestamps shared by evaluation, server events and training receipts.
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

/// Retain the existing UTC offset and 0, 3, 6 or 9 fractional digits on disk.
fn format_utc(value: OffsetDateTime) -> String {
    let mut text = value.format(&Rfc3339).expect("UTC time in RFC 3339 range");
    let offset = text.pop();
    debug_assert_eq!(offset, Some('Z'));
    if let Some((_, fraction)) = text.rsplit_once('.') {
        let padding = (3 - fraction.len() % 3) % 3;
        text.push_str(&"00"[..padding]);
    }
    text.push_str("+00:00");
    text
}

/// Current time in the same RFC 3339 representation as existing receipts.
pub fn now() -> String {
    format_utc(OffsetDateTime::now_utc())
}

/// Parse an RFC 3339 timestamp and round down to epoch milliseconds.
pub fn parse_millis(input: &str) -> Result<i64, time::error::Parse> {
    let timestamp = OffsetDateTime::parse(input, &Rfc3339)?;
    Ok(timestamp.unix_timestamp_nanos().div_euclid(1_000_000) as i64)
}

/// Convert epoch milliseconds to an RFC 3339 UTC timestamp.
pub fn from_millis(millis: i64) -> Option<String> {
    OffsetDateTime::from_unix_timestamp_nanos(i128::from(millis) * 1_000_000)
        .ok()
        .filter(|ts| (0..=9999).contains(&ts.year()))
        .map(format_utc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_existing_receipt_precision() {
        for (ns, fraction) in [
            (0, ""),
            (100_000_000, ".100"),
            (10_000, ".000010"),
            (1, ".000000001"),
        ] {
            let at = OffsetDateTime::from_unix_timestamp_nanos(ns).unwrap();
            let text = format_utc(at);
            assert_eq!(text, format!("1970-01-01T00:00:00{fraction}+00:00"));
            assert_eq!(parse_millis(&text).unwrap(), (ns / 1_000_000) as i64);
        }
    }

    #[test]
    fn accepts_offset_and_zulu_times_and_rejects_invalid_receipts() {
        assert_eq!(parse_millis("1970-01-01T01:00:00+01:00").unwrap(), 0);
        assert_eq!(parse_millis("1969-12-31T23:59:59.999999Z").unwrap(), -1);
        assert_eq!(from_millis(-1).unwrap(), "1969-12-31T23:59:59.999+00:00");
        assert!(parse_millis("2026-02-30T01:00:00Z").is_err());
        assert!(parse_millis("1970-01-01T00:00:00").is_err());
        assert!(from_millis(i64::MAX).is_none());
    }
}
