//! G3. Observing the jet must leave both the bore and receiver untouched.
use flute_live::Voice;
use std::process::Command;

#[test]
fn observing_does_not_drive_the_flute() {
    let result = Command::new("python3")
        .current_dir("../tools")
        .args([
            "-c",
            "from flute_live import card
c = card()
a = c['positions'][7]
print(*c['device'], *a['sustain'], *a['pads'])",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let values: Vec<f64> = std::str::from_utf8(&result.stdout)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let drive = values[208..].try_into().unwrap();
    let make = || Voice::new(&values[..203], &values[203..208]).unwrap();
    let (mut view, mut dry) = (make(), make());
    let mut peak = 0.0_f32;
    for i in 0..6000 {
        let (stereo, flux) = view.sample(&drive, i % 128 == 127).unwrap();
        assert_eq!((stereo, flux), dry.sample(&drive, false).unwrap());
        peak = peak.max(stereo[0].abs());
    }
    assert!((0.001..1.).contains(&peak));
}
