//! Walking-floor trailer description and fluid and load readings.

pub use fs_runtime::landfill::unload::*;

#[test]
fn first_empty_frame_matches_the_original_walking_floor() {
    let mut trailer = Unload::new(Trailer {
        bore_m: 0.102,
        rod_m: 0.045,
        stroke_m: 0.2,
        group_kg: 400.0,
        load_length_m: 14.49,
        load_width_m: 2.47,
        load_height_m: 2.4,
        load_kg_m3: 260.0,
    })
    .unwrap();
    // 353.6 s at ten frames per second, including the first empty frame.
    let empty = (1..=3600).find(|_| trailer.step(0.1).unwrap().load_kg == 0.0);
    assert_eq!(empty, Some(3536));
}
