//! Consolidated `fs-lbm` `lbm_lubrication_films` integration tests (bead 3gc12.10.2).

#[path = "../carreau_film_thickness.rs"]
mod carreau_film_thickness;
#[path = "../carreau_sheared_film.rs"]
mod carreau_sheared_film;
#[path = "../carreau_yasuda.rs"]
mod carreau_yasuda;
#[path = "../dry_lubricated_disk.rs"]
mod dry_lubricated_disk;
#[path = "../dry_lubricated_spheres3.rs"]
mod dry_lubricated_spheres3;
#[path = "../film_band.rs"]
mod film_band;
#[cfg(feature = "component")]
mod runoff;
#[path = "../finite_lubricated_planes3.rs"]
mod finite_lubricated_planes3;
#[path = "../lubricated_partial_saturation3.rs"]
mod lubricated_partial_saturation3;
#[path = "../lubricated_planes3.rs"]
mod lubricated_planes3;
#[path = "../mixed_lubrication_surfaces3.rs"]
mod mixed_lubrication_surfaces3;
#[path = "../moving_lubrication_carriers3.rs"]
mod moving_lubrication_carriers3;
#[path = "../moving_lubrication_surfaces3.rs"]
mod moving_lubrication_surfaces3;
#[path = "../pair_tangential_lubrication3.rs"]
mod pair_tangential_lubrication3;
#[path = "../shared_lubrication_carriers3.rs"]
mod shared_lubrication_carriers3;
#[path = "../spinning_lubrication_planes3.rs"]
mod spinning_lubrication_planes3;
#[path = "../tangential_lubrication3.rs"]
mod tangential_lubrication3;
