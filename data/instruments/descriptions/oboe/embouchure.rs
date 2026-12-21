// Working aperture on the soaked-cane card, with lips in place. Equate
// the static shift between free and working gaps to the deflection under
// 20 gf per side. The upper/lower split uses two players' medium values
// in descriptions/players/mouthpiece-lip-force-clemente-2019.tsv (T4).
// They are support forces, not a record of any one attack.
// Estimated mode participation near the tip, tissue backing overlap (m),
// and jaw travel per change in opening. None measured on this player.
respiratory::Grip {
    upper: 23. * 0.00980665,
    lower: 17. * 0.00980665,
    arm: 0.8,
    backing: 0.0004,
    travel: 3.,
}
