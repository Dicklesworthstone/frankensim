//! Terminal release-built CBC exactness E2E probe consumed by
//! `scripts/ci/e2e_cbc_exact.sh` (bead `frankensim-epic-bedrock-6ys.20.10`).
//!
//! Consumes every landed CBC contribution without reimplementing them:
//! - schema-v4 admission & schedule (`fs_rand::cbc`),
//! - fallible storage & limb microcursors (`fs_rand::cbc_limb`, `fs_rand::cbc_exec`),
//! - transactional executor & contribution (`CbcExecutor::execution_contribution`),
//! - synchronous budgeted facade (`Lattice::try_cbc_with_contribution`),
//! - canonical state, resume, fork & cross-ISA policy (`fs_rand::cbc_state`),
//! - separately admitted certified execution, first-component theorem, linked
//!   chain audit, and metered zero-allocation checker (`fs_rand::cbc_cert`).

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use fs_rand::cbc::{CbcAdmissionError, CbcBudget, CbcExecutionMode, CbcProblem};
use fs_rand::cbc_cert::{
    CBC_CERTIFICATE_NO_CLAIM_POLICY, CbcCertError, CbcCertificateBudget, CbcCertificateReceipt,
    CbcCertifiedAdmission, CbcCertifiedAdmissionError, CbcCertifiedExecError, CbcCertifiedExecutor,
    CbcCheckerAdmission, CbcCheckerAdmissionError, CbcCheckerBudget, CbcCheckerError,
    CbcCheckerMode, CbcCheckerOutcome, CbcCheckerReceipt, CbcCheckerRunner,
    audit_certificate_chain_admitted, verify_certificate_chain_admitted,
    verify_first_component_theorem,
};
use fs_rand::cbc_exec::{CbcBoundary, CbcControl, CbcExecError, CbcExecutor, CbcRunStatus, CbcTileShape};
use fs_rand::cbc_state::{
    CbcContinuationAuthority, CbcCrossIsaPolicy, CbcDecodeLimits, CbcState, CbcStateError,
    CbcTargetCompatibilityClass, sha256_domain, verify_cbc_state_deep,
};
use fs_rand::qmc::{CBC_FACADE_NO_CLAIM_POLICY, CbcLatticeError, DEFAULT_CBC_BUDGET, Lattice};

fn hex32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn target_fingerprint() -> String {
    let endian = if cfg!(target_endian = "little") {
        "le"
    } else {
        "be"
    };
    format!(
        "{}-{}-{}-{}bit",
        env::consts::ARCH,
        env::consts::OS,
        endian,
        usize::BITS
    )
}

fn run_emit_study(out_dir: &Path, profile: &str) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let cases: &[(u32, usize)] = match profile {
        "smoke" => &[(3, 1), (5, 4), (6, 3), (8, 4), (12, 3), (16, 4)],
        "full" => &[(3, 1), (5, 4), (6, 3), (8, 4), (12, 3), (16, 4), (64, 4), (127, 4)],
        other => return Err(format!("unknown study profile: {other}")),
    };

    let fp = target_fingerprint();
    let mut manifest_lines = Vec::new();
    let mut sample_saved = false;

    for (seq, &(n, dim)) in cases.iter().enumerate() {
        let problem = CbcProblem::new(n, dim).map_err(|e| format!("problem ({n},{dim}): {e}"))?;

        // 1. Synchronous facade contribution (.20.2)
        let (facade_lat, facade_contrib) =
            Lattice::try_cbc_with_contribution(n, dim, DEFAULT_CBC_BUDGET)
                .map_err(|e| format!("try_cbc ({n},{dim}): {e}"))?;
        if facade_contrib.no_claim_boundary != CBC_FACADE_NO_CLAIM_POLICY {
            return Err("facade no_claim_boundary mismatch".into());
        }

        // 2. Transactional executor contribution (.20.3/.20.5/.20.6/.20.7)
        let base_adm = problem
            .admit(CbcBudget::UNBOUNDED)
            .map_err(|e| format!("base admit ({n},{dim}): {e}"))?;
        let mut base_exec = CbcExecutor::new(base_adm).map_err(|e| format!("base exec: {e:?}"))?;
        let st = base_exec
            .run(
                &mut || CbcControl::Continue,
                CbcTileShape::with_limbs(2, 3, 8).unwrap(),
                u128::MAX,
            )
            .map_err(|e| format!("base run: {e:?}"))?;
        if st != CbcRunStatus::Completed {
            return Err(format!("base exec status {st:?}"));
        }
        let exec_contrib = base_exec.execution_contribution();
        let base_lat = base_exec.into_lattice().ok_or("missing base lattice")?;
        if base_lat.z != facade_lat.z {
            return Err(format!("executor vs facade mismatch for ({n},{dim})"));
        }

        // 3. Separately admitted certified execution + atomic publication (.20.9)
        let cert_est = CbcCertifiedAdmission::estimate_problem(problem)
            .map_err(|e| format!("cert est: {e:?}"))?;
        let exact_cert_budget = CbcCertificateBudget::new(
            cert_est.certificate_work_units(),
            cert_est.certificate_memory_bytes(),
            cert_est.total_work_units(),
            cert_est.total_memory_bytes(),
        );
        let cert_adm = CbcCertifiedAdmission::admit(problem, exact_cert_budget)
            .map_err(|e| format!("cert admit: {e:?}"))?;
        let mut cert_exec =
            CbcCertifiedExecutor::new(cert_adm).map_err(|e| format!("cert exec: {e:?}"))?;
        let (cst, _crcpt) = cert_exec
            .run_with_receipt(
                &mut || CbcControl::Continue,
                CbcTileShape::with_limbs(3, 5, 16).unwrap(),
                cert_est.total_work_units(),
            )
            .map_err(|e| format!("cert run: {e:?}"))?;
        if cst != CbcRunStatus::Completed {
            return Err(format!("cert run status {cst:?}"));
        }
        let cert_contrib = cert_exec.certificate_contribution();
        if cert_contrib.no_claim_boundary != CBC_CERTIFICATE_NO_CLAIM_POLICY {
            return Err("cert no_claim_boundary mismatch".into());
        }

        // 4. Canonical state snapshot & deep verification (.20.8)
        let mut auth = CbcContinuationAuthority::new_root(&cert_adm.base_admission())
            .map_err(|e| format!("auth root: {e:?}"))?;
        let (paused_state, _) = cert_exec
            .pause_state(&mut auth, None, &mut || CbcControl::Continue)
            .map_err(|e| format!("pause_state: {e:?}"))?;
        let state_bytes = paused_state
            .to_canonical_bytes()
            .map_err(|e| format!("to_canonical_bytes: {e:?}"))?;
        let state_contrib = paused_state.contribution(CbcCrossIsaPolicy::StrictSameTarget);
        verify_cbc_state_deep(
            &paused_state,
            &cert_adm.base_admission(),
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut || CbcControl::Continue,
        )
        .map_err(|e| format!("verify_cbc_state_deep: {e:?}"))?;

        let (cert_lat, first_rcpt, rcpts) = cert_exec
            .into_certified_result()
            .map_err(|e| format!("into_certified_result: {e:?}"))?;
        if cert_lat.z != facade_lat.z {
            return Err(format!("certified vs facade generator mismatch for ({n},{dim})"));
        }

        // 5. Repeat same-ISA run determinism check (G5)
        let mut repeat_exec =
            CbcCertifiedExecutor::new(cert_adm).map_err(|e| format!("repeat exec: {e:?}"))?;
        repeat_exec
            .run(
                &mut || CbcControl::Continue,
                CbcTileShape::with_limbs(1, 2, 4).unwrap(),
                cert_est.total_work_units(),
            )
            .map_err(|e| format!("repeat run: {e:?}"))?;
        if repeat_exec.certificate_contribution() != cert_contrib {
            return Err(format!("same-ISA replay drift detected for ({n},{dim})"));
        }

        // 6. Linked prefix-chain audit & metered checker (.20.9)
        verify_first_component_theorem(n, cert_lat.z[0])
            .map_err(|e| format!("first component theorem: {e:?}"))?;
        verify_certificate_chain_admitted(cert_adm, &first_rcpt, &rcpts)
            .map_err(|e| format!("chain consistency: {e:?}"))?;
        let chain_report = audit_certificate_chain_admitted(cert_adm, &first_rcpt, &rcpts)
            .map_err(|e| format!("chain full minimality: {e:?}"))?;
        if !chain_report.is_complete_lattice_chain
            || chain_report.chain_root_digest != cert_contrib.certificate_chain_root
        {
            return Err("chain report mismatch".into());
        }

        let mut checker_receipt_hex = String::from("none");
        let mut checker_work = 0_u128;
        if let Some(last_rcpt) = rcpts.last() {
            let chk_est = CbcCheckerAdmission::estimate_for(
                cert_adm,
                &last_rcpt.certificate,
                CbcCheckerMode::FullMinimality,
            )
            .map_err(|e| format!("checker est: {e:?}"))?;
            let chk_adm = CbcCheckerAdmission::admit(
                cert_adm,
                &last_rcpt.certificate,
                CbcCheckerMode::FullMinimality,
                CbcCheckerBudget::new(chk_est.work_units(), chk_est.memory_bytes()),
            )
            .map_err(|e| format!("checker admit: {e:?}"))?;
            let mut runner = CbcCheckerRunner::new(chk_adm, &last_rcpt.certificate)
                .map_err(|e| format!("checker runner: {e:?}"))?;
            let chk_rcpt = runner
                .run(
                    &mut || CbcControl::Continue,
                    CbcTileShape::new(4, 4).unwrap(),
                    chk_est.work_units(),
                )
                .map_err(|e| format!("checker run: {e:?}"))?;
            if chk_rcpt.outcome != CbcCheckerOutcome::Verified {
                return Err(format!("checker outcome not Verified: {:?}", chk_rcpt.outcome));
            }
            chk_rcpt
                .verify_integrity()
                .map_err(|e| format!("checker receipt integrity: {e:?}"))?;
            checker_work = chk_rcpt.work_spent;
            checker_receipt_hex = hex32(&chk_rcpt.receipt_digest);

            // Persist canonical sample artifacts once for artifact-only --replay.
            if !sample_saved && n == 16 && dim == 4 {
                fs::write(out_dir.join("cbc_state_sample.bin"), &state_bytes)
                    .map_err(|e| format!("write state sample: {e}"))?;
                fs::write(
                    out_dir.join("cbc_receipt_sample.bin"),
                    last_rcpt.to_canonical_le_bytes(),
                )
                .map_err(|e| format!("write receipt sample: {e}"))?;
                fs::write(
                    out_dir.join("cbc_checker_receipt_sample.bin"),
                    chk_rcpt.to_canonical_le_bytes(),
                )
                .map_err(|e| format!("write checker sample: {e}"))?;
                sample_saved = true;
            }
        }

        let z_json = cert_lat
            .z
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let row = format!(
            "{{\"schema\":\"cbc-e2e-v3\",\"seq\":{},\"profile\":\"{}\",\"target\":\"{}\",\"n\":{},\"dim\":{},\"prefix\":[{}],\"schedule_root\":\"{}\",\"admission_root\":\"{}\",\"state_root\":\"{}\",\"chain_root\":\"{}\",\"generator_root\":\"{}\",\"checker_receipt_root\":\"{}\",\"facade_work\":{},\"exec_work\":{},\"cert_total_work\":{},\"checker_work\":{},\"state_bytes\":{},\"shares_crate_arithmetic_primitives\":true,\"authority\":\"certified-exhaustive-linked\",\"no_claim\":\"same-isa-no-subquadratic-no-rss\"}}",
            seq + 1,
            profile,
            fp,
            n,
            dim,
            z_json,
            hex32(&cert_contrib.schedule_digest),
            hex32(&cert_contrib.certified_admission_digest),
            hex32(&state_contrib.lineage.state_root),
            hex32(&cert_contrib.certificate_chain_root),
            hex32(&facade_contrib.generator_digest),
            checker_receipt_hex,
            facade_contrib.work_spent,
            exec_contrib.work_spent,
            cert_contrib.total_work_spent,
            checker_work,
            state_bytes.len(),
        );
        manifest_lines.push(row);
    }

    if !sample_saved {
        return Err("study did not persist canonical replay artifacts".into());
    }
    let manifest_body = format!("{}\n", manifest_lines.join("\n"));
    let manifest_digest = sha256_domain(
        b"org.frankensim.fs-rand.cbc-e2e-manifest.v1",
        manifest_body.as_bytes(),
    );
    fs::write(out_dir.join("cbc_study_manifest.jsonl"), &manifest_body)
        .map_err(|e| format!("write manifest: {e}"))?;
    fs::write(
        out_dir.join("cbc_study_manifest.sha256"),
        format!("{}\n", hex32(&manifest_digest)),
    )
    .map_err(|e| format!("write manifest sha256: {e}"))?;
    println!(
        "{{\"stage\":\"emit-study\",\"profile\":\"{}\",\"cases\":{},\"manifest_sha256\":\"{}\",\"artifacts\":[\"cbc_study_manifest.jsonl\",\"cbc_study_manifest.sha256\",\"cbc_state_sample.bin\",\"cbc_receipt_sample.bin\",\"cbc_checker_receipt_sample.bin\"]}}",
        profile,
        cases.len(),
        hex32(&manifest_digest)
    );
    Ok(())
}

fn run_verify_artifacts(out_dir: &Path) -> Result<(), String> {
    let manifest_text = fs::read_to_string(out_dir.join("cbc_study_manifest.jsonl"))
        .map_err(|e| format!("read manifest: {e}"))?;
    let expected_sha = fs::read_to_string(out_dir.join("cbc_study_manifest.sha256"))
        .map_err(|e| format!("read manifest sha256: {e}"))?;
    let actual_sha = hex32(&sha256_domain(
        b"org.frankensim.fs-rand.cbc-e2e-manifest.v1",
        manifest_text.as_bytes(),
    ));
    if actual_sha != expected_sha.trim() {
        return Err("manifest digest mismatch on artifact replay".into());
    }

    // Independently decode and deep-verify the retained canonical CbcState binary artifact.
    let state_bytes = fs::read(out_dir.join("cbc_state_sample.bin"))
        .map_err(|e| format!("read state sample: {e}"))?;
    let problem = CbcProblem::new(16, 4).unwrap();
    let est = CbcCertifiedAdmission::estimate_problem(problem).unwrap();
    let cert_adm = CbcCertifiedAdmission::admit(
        problem,
        CbcCertificateBudget::new(
            est.certificate_work_units(),
            est.certificate_memory_bytes(),
            est.total_work_units(),
            est.total_memory_bytes(),
        ),
    )
    .unwrap();
    let base_adm = cert_adm.base_admission();
    let limits = CbcDecodeLimits::from_admission(&base_adm);
    let state = CbcState::from_canonical_bytes_checked(
        &state_bytes,
        &limits,
        &mut || CbcControl::Continue,
    )
    .map_err(|e| format!("decode retained state sample: {e:?}"))?;
    let audit = verify_cbc_state_deep(
        &state,
        &base_adm,
        CbcCrossIsaPolicy::StrictSameTarget,
        &mut || CbcControl::Continue,
    )
    .map_err(|e| format!("deep verify retained state sample: {e:?}"))?;

    // Cryptographically verify retained canonical certificate & checker receipt
    // artifacts end-to-end (magic, framing, payload hashes, and outer digests).
    let rcpt_bytes = fs::read(out_dir.join("cbc_receipt_sample.bin"))
        .map_err(|e| format!("read receipt sample: {e}"))?;
    let rcpt_digest = CbcCertificateReceipt::verify_canonical_le_bytes(&rcpt_bytes)
        .map_err(|e| format!("verify retained certificate receipt: {e:?}"))?;
    let chk_bytes = fs::read(out_dir.join("cbc_checker_receipt_sample.bin"))
        .map_err(|e| format!("read checker receipt sample: {e}"))?;
    let chk_digest = CbcCheckerReceipt::verify_canonical_le_bytes(&chk_bytes)
        .map_err(|e| format!("verify retained checker receipt: {e:?}"))?;

    // Bind all three verified cryptographic roots directly to the (n=16, dim=4) manifest row.
    let root_hex = hex32(&audit.state_root);
    let rcpt_hex = hex32(&rcpt_digest);
    let chk_hex = hex32(&chk_digest);
    let sample_row = manifest_text
        .lines()
        .find(|line| line.contains("\"n\":16,\"dim\":4,"))
        .ok_or_else(|| String::from("manifest missing (n=16, dim=4) sample row"))?;
    if !sample_row.contains(&format!("\"state_root\":\"{root_hex}\"")) {
        return Err("retained state_root disagrees with (n=16, dim=4) manifest row".into());
    }
    if !sample_row.contains(&format!("\"chain_root\":\"{rcpt_hex}\"")) {
        return Err("retained certificate receipt digest disagrees with manifest chain_root".into());
    }
    if !sample_row.contains(&format!("\"checker_receipt_root\":\"{chk_hex}\"")) {
        return Err("retained checker receipt digest disagrees with manifest checker_receipt_root".into());
    }

    println!(
        "{{\"stage\":\"verify-artifacts\",\"status\":\"verified\",\"manifest_sha256\":\"{}\",\"verified_state_root\":\"{}\",\"verified_receipt_root\":\"{}\",\"verified_checker_root\":\"{}\",\"verified_products\":{},\"verified_certificates\":{}}}",
        actual_sha, root_hex, rcpt_hex, chk_hex, audit.verified_products, audit.verified_certificates
    );
    Ok(())
}

fn run_negative(case: &str) -> Result<(), String> {
    match case {
        "budget-one-under" => {
            let p = CbcProblem::new(16, 4).unwrap();
            let est = p.estimate().unwrap();
            match Lattice::try_cbc(16, 4, CbcBudget::new(est.work_units() - 1, est.logical_state_bytes())) {
                Err(CbcLatticeError::Admission(CbcAdmissionError::WorkBudgetExceeded { .. })) => {}
                other => return Err(format!("base one-under work not refused: {other:?}")),
            }
            let cest = CbcCertifiedAdmission::estimate_problem(p).unwrap();
            match CbcCertifiedAdmission::admit(
                p,
                CbcCertificateBudget::new(
                    cest.certificate_work_units() - 1,
                    cest.certificate_memory_bytes(),
                    cest.total_work_units(),
                    cest.total_memory_bytes(),
                ),
            ) {
                Err(CbcCertifiedAdmissionError::CertificateWorkBudgetExceeded { .. }) => {}
                other => return Err(format!("cert one-under work not refused: {other:?}")),
            }
            let cert_adm =
                CbcCertifiedAdmission::admit(p, CbcCertificateBudget::UNBOUNDED).unwrap();
            let mut exec = CbcCertifiedExecutor::new(cert_adm).unwrap();
            exec.run(&mut || CbcControl::Continue, CbcTileShape::new(4, 4).unwrap(), u128::MAX)
                .unwrap();
            let cert = &exec.certificates()[0];
            let chk_est = CbcCheckerAdmission::estimate_for(
                cert_adm,
                cert,
                CbcCheckerMode::FullMinimality,
            )
            .unwrap();
            match CbcCheckerAdmission::admit(
                cert_adm,
                cert,
                CbcCheckerMode::FullMinimality,
                CbcCheckerBudget::new(chk_est.work_units() - 1, chk_est.memory_bytes()),
            ) {
                Err(CbcCheckerAdmissionError::WorkBudgetExceeded { .. }) => {}
                other => return Err(format!("checker one-under work not refused: {other:?}")),
            }
            Ok(())
        }
        "certificate-tamper" => {
            let p = CbcProblem::new(16, 4).unwrap();
            let adm = CbcCertifiedAdmission::admit(p, CbcCertificateBudget::UNBOUNDED).unwrap();
            let mut exec = CbcCertifiedExecutor::new(adm).unwrap();
            exec.run(&mut || CbcControl::Continue, CbcTileShape::new(4, 4).unwrap(), u128::MAX)
                .unwrap();
            let (_, first, receipts) = exec.into_certified_result().unwrap();

            // Disconnected chain head
            let disconnected: Vec<CbcCertificateReceipt> = vec![receipts[1].clone()];
            if !matches!(
                audit_certificate_chain_admitted(adm, &first, &disconnected),
                Err(CbcCertError::ChainLinkMismatch { index: 0, .. })
            ) {
                return Err("disconnected chain was not refused".into());
            }

            // Corrupted score limb
            let mut bad = receipts;
            bad[0].certificate.winning_score_limbs[0] ^= 1;
            if audit_certificate_chain_admitted(adm, &first, &bad).is_ok() {
                return Err("corrupted winning limb was not refused".into());
            }
            Ok(())
        }
        "stale-mixed-identity" => {
            let p = CbcProblem::new(16, 4).unwrap();
            let adm_a = CbcCertifiedAdmission::admit(p, CbcCertificateBudget::UNBOUNDED).unwrap();
            let est = adm_a.estimate();
            let adm_b = CbcCertifiedAdmission::admit(
                p,
                CbcCertificateBudget::new(
                    est.certificate_work_units(),
                    est.certificate_memory_bytes(),
                    est.total_work_units(),
                    est.total_memory_bytes(),
                ),
            )
            .unwrap();
            let mut exec = CbcCertifiedExecutor::new(adm_a).unwrap();
            exec.run(&mut || CbcControl::Continue, CbcTileShape::new(4, 4).unwrap(), u128::MAX)
                .unwrap();
            let (_, first, receipts) = exec.into_certified_result().unwrap();
            if audit_certificate_chain_admitted(adm_b, &first, &receipts).is_ok() {
                return Err("cross-budget admission mismatch was not refused".into());
            }
            let chk_adm = CbcCheckerAdmission::admit(
                adm_a,
                &receipts[0].certificate,
                CbcCheckerMode::FullMinimality,
                CbcCheckerBudget::UNBOUNDED,
            )
            .unwrap();
            if !matches!(
                CbcCheckerRunner::new(chk_adm, &receipts[1].certificate),
                Err(CbcCheckerError::AdmissionMismatch)
            ) {
                return Err("swapped certificate was not refused by checker".into());
            }
            Ok(())
        }
        "fork-budget-reissuance" => {
            let p = CbcProblem::new(12, 3).unwrap();
            let base = p.admit_for(CbcExecutionMode::Certified, CbcBudget::UNBOUNDED).unwrap();
            let mut exec = CbcExecutor::new(base).unwrap();
            exec.enable_certificates().unwrap();
            let mut first_poll = true;
            let _ = exec
                .run(
                    &mut || {
                        if first_poll {
                            first_poll = false;
                            CbcControl::Continue
                        } else {
                            CbcControl::Cancel
                        }
                    },
                    CbcTileShape::new(2, 2).unwrap(),
                    u128::MAX,
                )
                .unwrap();
            let mut auth = CbcContinuationAuthority::new_root(&base).unwrap();
            let (snap, _) = auth
                .pause_executor(&exec, &base, None, &mut || CbcControl::Continue)
                .unwrap();
            let rem = snap.remaining_budget_authority;
            if !matches!(
                auth.fork_state(&snap, &base, &[rem, 1], &mut || CbcControl::Continue),
                Err(CbcStateError::InsufficientBudgetAuthority { .. })
            ) {
                return Err("over-partitioned fork budget was not refused".into());
            }
            // Consume once via resume, then verify duplicate resume refuses DuplicateContinuation!
            let _ = auth
                .resume_from_state(
                    snap.clone(),
                    &base,
                    CbcCrossIsaPolicy::StrictSameTarget,
                    false,
                    &mut || CbcControl::Continue,
                )
                .unwrap();
            if !matches!(
                auth.resume_from_state(
                    snap,
                    &base,
                    CbcCrossIsaPolicy::StrictSameTarget,
                    false,
                    &mut || CbcControl::Continue,
                ),
                Err(CbcStateError::DuplicateContinuation { .. })
            ) {
                return Err("duplicate continuation token replay was not refused".into());
            }
            Ok(())
        }
        "cross-isa-strict-refusal" => {
            let p = CbcProblem::new(8, 3).unwrap();
            let base = p.admit(CbcBudget::UNBOUNDED).unwrap();
            let exec = CbcExecutor::new(base).unwrap();
            let mut auth = CbcContinuationAuthority::new_root(&base).unwrap();
            let (mut snap, _) = auth
                .pause_executor(&exec, &base, None, &mut || CbcControl::Continue)
                .unwrap();
            let foreign_bits = if usize::BITS == 64 { 32 } else { 64 };
            snap.target_class = CbcTargetCompatibilityClass {
                pointer_width_bits: foreign_bits,
                host_endianness_tag: snap.target_class.host_endianness_tag,
                determinism_mode: snap.target_class.determinism_mode,
            };
            if !matches!(
                fs_rand::cbc_state::verify_cbc_state(&snap, &base, CbcCrossIsaPolicy::StrictSameTarget),
                Err(CbcStateError::TargetIncompatible { .. })
            ) {
                return Err("cross-ISA strict target incompatibility was not refused".into());
            }
            Ok(())
        }
        "cancel-and-poison" => {
            let p = CbcProblem::new(8, 3).unwrap();
            let adm = CbcCertifiedAdmission::admit(p, CbcCertificateBudget::UNBOUNDED).unwrap();
            let mut exec = CbcCertifiedExecutor::new(adm).unwrap();
            let (st, rcpt) = exec
                .run_with_receipt(&mut || CbcControl::Cancel, CbcTileShape::new(1, 1).unwrap(), 0)
                .unwrap();
            if st != CbcRunStatus::Cancelled(CbcBoundary::Entry) || rcpt.allowance_used != 0 {
                return Err(format!("entry cancel failed: {st:?} {rcpt:?}"));
            }
            // Silence Rust's default panic hook strictly around the intentional
            // hostile poll panic so E2E stderr stays clean and redacted.
            let prev_hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let poison_res = exec.run(
                &mut || panic!("hostile poll fault"),
                CbcTileShape::new(1, 1).unwrap(),
                100,
            );
            std::panic::set_hook(prev_hook);
            if !matches!(
                poison_res,
                Err(CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
                    reason: "hostile poll fault",
                }))
            ) || !exec.is_poisoned()
            {
                return Err(format!("poll panic not poisoned: {poison_res:?}"));
            }
            if !matches!(
                exec.into_certified_result(),
                Err(CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
                    reason: "hostile poll fault",
                }))
            ) {
                return Err("poisoned into_certified_result did not preserve Poisoned reason".into());
            }
            Ok(())
        }
        other => Err(format!("unknown negative case: {other}")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("emit-study") => {
            let out_dir = args.get(1).map(Path::new).unwrap_or_else(|| Path::new("."));
            let profile = args.get(2).map(String::as_str).unwrap_or("smoke");
            run_emit_study(out_dir, profile)
        }
        Some("verify-artifacts") => {
            let out_dir = args.get(1).map(Path::new).unwrap_or_else(|| Path::new("."));
            run_verify_artifacts(out_dir)
        }
        Some("negative") => {
            let case = args.get(1).map(String::as_str).unwrap_or("");
            run_negative(case)
        }
        _ => Err("usage: cbc_e2e_probe emit-study <dir> <smoke|full> | verify-artifacts <dir> | negative <case>".into()),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("cbc_e2e_probe error: {msg}");
            ExitCode::FAILURE
        }
    }
}
