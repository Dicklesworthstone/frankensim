(study "marquee-bracket-2d-journey-b"
  (seed 0x539)
  (versions (constellation :lock "2026-07"))
  (budget (wall 300s) (mem 1024MiB))
  (capability :cores 1 :mem 1024MiB :wall 300s :ops (study.*))
  (study.run "bracket-2d.fsim" :hash "cab2ec194ba6664dd29211e4c8f0238b48dfd5ef45cf37196c9df5920116e5ef"))
