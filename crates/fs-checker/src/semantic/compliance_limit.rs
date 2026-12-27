//! A lower limit on the compliance of every layout of a given area, recomputed
//! from one displacement field.
//!
//! The setting is the unit square in plane strain, clamped along the left edge,
//! with a uniform downward traction on a band of the right edge. For a layout
//! `Ω` of one linear elastic material and any displacement `u` that vanishes on
//! the clamp, minimum potential energy gives `C(Ω) >= 2 L(u) - ∫_Ω e(u)`, with
//! `L` the work of the traction and `e` stress times strain. Whatever `Ω` of
//! area at most `A` is, `∫_Ω e(u) <= m A + ∫_square max(e(u) - m, 0)` for every
//! `m >= 0`. The best multiple of `u` then gives
//!
//! `C(Ω) >= L(u)² / (m A + ∫_square max(e(u) - m, 0))`.
//!
//! `u` is bilinear in each cell, so `max(e - m, 0)` is convex along every line
//! parallel to an axis, and the mean of its four corner values over a rectangle
//! is never below its mean over that rectangle. Each cell is cut into 4 x 4
//! such rectangles. Every operation is rounded outward, so the lower end of the
//! result is a true limit however the displacement was found.

use super::{
    Cursor, INITIAL_SEMANTIC_SCHEMA_VERSION, LocalInterval, OperationBudget, PluginError,
    finite_scalar,
};
use fs_package::{Claim, SemanticWitness, SourceCertificateRequest};

/// Family of witnesses for a lower limit on compliance.
pub const COMPLIANCE_LIMIT_FAMILY: &str = "frankensim/compliance-lower-limit";
/// Most cells per side of the displacement lattice.
pub const MAX_COMPLIANCE_LIMIT_CELLS: usize = 32;
/// Rectangles per cell side for the energy integral.
const PARTS: usize = 4;
/// Floating-point operations charged per cell: 25 points at about 35 each.
const OPERATIONS_PER_CELL: u64 = 950;

/// Everything the limit depends on. Lengths are in metres, stresses in pascals.
#[derive(Debug, Clone, Copy)]
pub struct ComplianceLimit<'a> {
    /// First Lamé constant in plane strain.
    pub lame_lambda: f64,
    /// Shear modulus.
    pub lame_mu: f64,
    /// Magnitude of the downward traction.
    pub traction: f64,
    /// Lower and upper end of the loaded band on the right edge.
    pub band: [f64; 2],
    /// Largest material area a layout may have, as a part of the unit square.
    pub area: f64,
    /// The threshold `m`; any nonnegative number gives a valid limit.
    pub threshold: f64,
    /// Displacement at the lattice nodes, row by row from the bottom.
    pub displacement: &'a [[f64; 2]],
}

impl ComplianceLimit<'_> {
    /// The limit as a claim that carries its own proof. Its interval encloses
    /// the value of the formula above, so its LOWER end is the limit.
    ///
    /// # Errors
    /// Says which input rules a limit out: a displacement that moves the clamp,
    /// a load that does no work, or numbers outside their range.
    pub fn claim(&self, id: impl Into<String>) -> Result<Claim, String> {
        let mut budget = OperationBudget::new(super::MAX_SEMANTIC_OPERATIONS);
        let limit = self.evaluate(&mut budget).map_err(|error| error.detail)?;
        Ok(Claim::from_portable_certificate(
            id,
            self.statement(),
            limit.lo,
            limit.hi,
            COMPLIANCE_LIMIT_FAMILY,
            SemanticWitness::new(
                COMPLIANCE_LIMIT_FAMILY,
                INITIAL_SEMANTIC_SCHEMA_VERSION,
                self.payload(),
            ),
        ))
    }

    /// The only sentence this family can prove for these inputs.
    fn statement(&self) -> String {
        format!(
            "Every layout of one linear elastic material on the unit square, in plane strain with Lame constants {} and {} Pa, clamped along the left edge and loaded by a downward traction of {} Pa on the right edge from {} to {} m, has a compliance (J per metre of thickness) of at least the lower end of this interval if its material area is at most {} m^2.",
            self.lame_lambda, self.lame_mu, self.traction, self.band[0], self.band[1], self.area
        )
    }

    fn scalars(&self) -> [f64; 7] {
        [
            self.lame_lambda,
            self.lame_mu,
            self.traction,
            self.band[0],
            self.band[1],
            self.area,
            self.threshold,
        ]
    }

    fn payload(&self) -> Vec<u8> {
        self.scalars()
            .iter()
            .chain(self.displacement.iter().flatten())
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect()
    }

    fn cells(&self) -> Result<usize, PluginError> {
        (1..=MAX_COMPLIANCE_LIMIT_CELLS)
            .find(|n| (n + 1) * (n + 1) == self.displacement.len())
            .ok_or_else(|| {
                PluginError::resource(
                    "the displacement must fill a square lattice of 1 to 32 cells per side",
                )
            })
    }

    fn admit(&self) -> Result<usize, PluginError> {
        let n = self.cells()?;
        if self
            .scalars()
            .iter()
            .chain(self.displacement.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(PluginError::malformed("every number must be finite"));
        }
        let bulk =
            LocalInterval::point(self.lame_lambda).add(LocalInterval::point(self.lame_mu))?;
        if self.lame_mu <= 0.0 || bulk.lo <= 0.0 {
            return Err(PluginError::malformed(
                "the Lame constants must give a positive stiffness in shear and in plane compression",
            ));
        }
        if self.traction <= 0.0
            || !(0.0 <= self.band[0] && self.band[0] < self.band[1] && self.band[1] <= 1.0)
        {
            return Err(PluginError::malformed(
                "the traction must be positive and act on a band inside the right edge",
            ));
        }
        if !(self.area > 0.0 && self.area <= 1.0) || self.threshold < 0.0 {
            return Err(PluginError::malformed(
                "the area must lie in (0, 1] and the threshold must not be negative",
            ));
        }
        if self
            .displacement
            .chunks(n + 1)
            .any(|row| row[0] != [0.0, 0.0])
        {
            return Err(PluginError::malformed(
                "the displacement moves the clamped edge",
            ));
        }
        Ok(n)
    }

    fn evaluate(&self, budget: &mut OperationBudget) -> Result<LocalInterval, PluginError> {
        let n = self.admit()?;
        budget.charge((n * n) as u64 * OPERATIONS_PER_CELL)?;
        let work = self.load_work(n)?;
        if work.lo <= 0.0 {
            return Err(PluginError::malformed(
                "the load does no work on this displacement",
            ));
        }
        let bound = LocalInterval::point(self.threshold)
            .mul(LocalInterval::point(self.area))?
            .add(self.excess(n)?)?;
        if bound.lo <= 0.0 {
            return Err(PluginError::malformed("the displacement stores no energy"));
        }
        let limit = work.mul(work)?.div(bound)?;
        LocalInterval::finite(limit.lo, limit.hi)
    }

    /// Work of the traction, `L(u)`: `u` is linear along each cell edge.
    fn load_work(&self, n: usize) -> Result<LocalInterval, PluginError> {
        let cells = whole(n);
        let mut sum = LocalInterval::point(0.0);
        for j in 0..n {
            let part = |end: f64| -> Result<LocalInterval, PluginError> {
                let at = LocalInterval::point(end).mul(cells)?.sub(whole(j))?;
                Ok(LocalInterval {
                    lo: at.lo.clamp(0.0, 1.0),
                    hi: at.hi.clamp(0.0, 1.0),
                })
            };
            let (from, to) = (part(self.band[0])?, part(self.band[1])?);
            if to.hi <= from.lo {
                continue;
            }
            let bottom = LocalInterval::point(self.displacement[n + j * (n + 1)][1]);
            let top = LocalInterval::point(self.displacement[n + (j + 1) * (n + 1)][1]);
            let middle = from.add(to)?.mul(LocalInterval::point(0.5))?;
            let mean = bottom.add(top.sub(bottom)?.mul(middle)?)?;
            sum = sum.add(to.sub(from)?.mul(mean)?)?;
        }
        sum.neg()
            .mul(LocalInterval::point(self.traction))?
            .div(cells)
    }

    /// `∫_square max(e(u) - m, 0)` from above, by the mean of corner values.
    fn excess(&self, n: usize) -> Result<LocalInterval, PluginError> {
        let point = LocalInterval::point;
        let two_lambda = point(2.0 * self.lame_lambda);
        let normal = point(self.lame_lambda).add(point(2.0 * self.lame_mu))?;
        let cells = whole(n);
        let mut sum = point(0.0);
        for cell in 0..n * n {
            let node =
                |dx: usize, dy: usize| self.displacement[cell % n + dx + (cell / n + dy) * (n + 1)];
            let (a, b, c, d) = (node(0, 0), node(1, 0), node(1, 1), node(0, 1));
            // A derivative along one axis is linear along the other.
            let slope = |from: [f64; 2], to: [f64; 2], axis: usize| {
                point(to[axis]).sub(point(from[axis]))?.mul(cells)
            };
            let along = |first: LocalInterval,
                         last: LocalInterval|
             -> Result<[LocalInterval; PARTS + 1], PluginError> {
                let mut values = [first; PARTS + 1];
                values[PARTS] = last;
                for (part, value) in values.iter_mut().enumerate().take(PARTS).skip(1) {
                    let t = part as f64 / PARTS as f64;
                    *value = first.mul(point(1.0 - t))?.add(last.mul(point(t))?)?;
                }
                Ok(values)
            };
            let xx = along(slope(a, b, 0)?, slope(d, c, 0)?)?;
            let yx = along(slope(a, b, 1)?, slope(d, c, 1)?)?;
            let yy = along(slope(a, d, 1)?, slope(b, c, 1)?)?;
            let xy = along(slope(a, d, 0)?, slope(b, c, 0)?)?;
            for (q, (xx, yx)) in xx.into_iter().zip(yx).enumerate() {
                for (p, (yy, xy)) in yy.into_iter().zip(xy).enumerate() {
                    let shear = xy.add(yx)?;
                    let energy = normal
                        .mul(square(xx)?.add(square(yy)?)?)?
                        .add(two_lambda.mul(xx.mul(yy)?)?)?
                        .add(point(self.lame_mu).mul(square(shear)?)?)?;
                    let over = energy.sub(point(self.threshold))?;
                    let over = LocalInterval {
                        lo: over.lo.max(0.0),
                        hi: over.hi.max(0.0),
                    };
                    let edge = |at: usize| if at == 0 || at == PARTS { 0.5 } else { 1.0 };
                    sum = sum.add(over.mul(point(edge(p) * edge(q)))?)?;
                }
            }
        }
        sum.div(whole(n * n * PARTS * PARTS))
    }
}

fn whole(value: usize) -> LocalInterval {
    LocalInterval::point(value as f64)
}

fn square(value: LocalInterval) -> Result<LocalInterval, PluginError> {
    let magnitude = LocalInterval::point(value.abs_upper()?);
    let upper = magnitude.mul(magnitude)?;
    Ok(LocalInterval {
        lo: value.mul(value)?.lo.max(0.0),
        hi: upper.hi,
    })
}

/// Read the canonical payload: seven scalars, then the nodal displacement.
fn read(payload: &[u8]) -> Result<([f64; 7], Vec<[f64; 2]>), PluginError> {
    let mut cursor = Cursor::new(payload);
    let mut scalars = [0.0; 7];
    for value in &mut scalars {
        *value = finite_scalar(&mut cursor, "limit scalar")?;
    }
    let largest = (MAX_COMPLIANCE_LIMIT_CELLS + 1) * (MAX_COMPLIANCE_LIMIT_CELLS + 1);
    let mut displacement = Vec::new();
    while cursor.at < payload.len() {
        if displacement.len() == largest {
            return Err(PluginError::resource(
                "the displacement lattice exceeds 32 cells per side",
            ));
        }
        displacement.push([
            finite_scalar(&mut cursor, "displacement")?,
            finite_scalar(&mut cursor, "displacement")?,
        ]);
    }
    Ok((scalars, displacement))
}

fn from_parts<'a>(scalars: &[f64; 7], displacement: &'a [[f64; 2]]) -> ComplianceLimit<'a> {
    let [lame_lambda, lame_mu, traction, bottom, top, area, threshold] = *scalars;
    ComplianceLimit {
        lame_lambda,
        lame_mu,
        traction,
        band: [bottom, top],
        area,
        threshold,
        displacement,
    }
}

pub(super) fn verify(
    payload: &[u8],
    budget: &mut OperationBudget,
) -> Result<LocalInterval, PluginError> {
    let (scalars, displacement) = read(payload)?;
    from_parts(&scalars, &displacement).evaluate(budget)
}

/// Whether a claim says exactly what its own payload proves. The numbers are
/// recomputed separately; here the sentence, the producer and the certificate
/// address must also be the ones this family writes, so nothing in the claim
/// rests on anyone's word.
pub(crate) fn proves_itself(request: &SourceCertificateRequest<'_>) -> bool {
    let Some(witness) = request.semantic_witness else {
        return false;
    };
    if request.producer != COMPLIANCE_LIMIT_FAMILY
        || witness.family() != COMPLIANCE_LIMIT_FAMILY
        || witness.schema_version() != INITIAL_SEMANTIC_SCHEMA_VERSION
        || witness.content_hash() != request.certificate_hash
    {
        return false;
    }
    read(witness.canonical_payload()).is_ok_and(|(scalars, displacement)| {
        from_parts(&scalars, &displacement).statement() == request.statement
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{check, check_json};
    use fs_package::{EvidencePackage, Provenance};

    const SHEAR: [[f64; 2]; 4] = [[0.0, 0.0], [0.0, -0.5], [0.0, 0.0], [0.0, -0.5]];

    /// Uniform shear of one cell: `u_y = -x / 2`, so `e = mu / 4 = 2`.
    fn sheared(area: f64, threshold: f64) -> ComplianceLimit<'static> {
        ComplianceLimit {
            lame_lambda: 12.0,
            lame_mu: 8.0,
            traction: 4.0,
            band: [0.375, 0.625],
            area,
            threshold,
            displacement: &SHEAR,
        }
    }

    fn package(claim: Claim) -> EvidencePackage {
        EvidencePackage::new(Provenance::new("test", "lock")).with_claim(claim)
    }

    #[test]
    fn uniform_shear_gives_the_hand_value() {
        // L = 4 * 0.25 * 0.5 = 0.5, so the limit is 0.25 / (m A + max(2 - m, 0)).
        for (area, threshold, value) in [(1.0, 0.0, 0.125), (0.5, 2.0, 0.25), (0.5, 1.0, 1.0 / 6.0)]
        {
            let claim = sheared(area, threshold).claim("limit").unwrap();
            let (lo, hi) = claim.declared_verified_interval_unverified().unwrap();
            assert!(
                lo <= value && value <= hi && hi - lo < 1e-12,
                "{area} {threshold}: {lo} {hi}"
            );
        }
    }

    #[test]
    fn a_limit_needs_no_outside_word_but_must_be_the_one_its_field_proves() {
        let limit = sheared(0.5, 2.0);
        let good = package(limit.claim("limit").unwrap());
        assert!(check(&good).passed(), "{:?}", check(&good).findings());
        let json = good.to_json().unwrap();
        assert!(check_json(&json, None, None).passed());

        let witness = || {
            SemanticWitness::new(
                COMPLIANCE_LIMIT_FAMILY,
                INITIAL_SEMANTIC_SCHEMA_VERSION,
                limit.payload(),
            )
        };
        let (lo, hi) = (0.25_f64.next_down(), 0.25_f64.next_up());
        let claim = |statement: String, raise: f64, producer: &str| {
            Claim::from_portable_certificate(
                "limit",
                statement,
                lo * raise,
                hi * raise,
                producer,
                witness(),
            )
        };
        let raised = claim(limit.statement(), 1.2, COMPLIANCE_LIMIT_FAMILY);
        assert!(!check(&package(raised)).passed(), "a limit raised by hand");
        let smaller = limit
            .statement()
            .replace("at most 0.5 m^2", "at most 0.75 m^2");
        assert_ne!(smaller, limit.statement());
        assert!(
            !check(&package(claim(smaller, 1.0, COMPLIANCE_LIMIT_FAMILY))).passed(),
            "another area"
        );
        assert!(
            !check(&package(claim(limit.statement(), 1.0, "someone else"))).passed(),
            "another producer"
        );
    }

    #[test]
    fn displacements_and_inputs_that_prove_nothing_are_refused() {
        let refusal = |limit: ComplianceLimit<'_>| limit.claim("limit").unwrap_err();
        let mut moved = SHEAR;
        moved[2] = [1e-300, 0.0];
        assert!(
            refusal(ComplianceLimit {
                displacement: &moved,
                ..sheared(0.5, 2.0)
            })
            .contains("clamped")
        );
        let upward = SHEAR.map(|[x, y]| [x, -y]);
        assert!(
            refusal(ComplianceLimit {
                displacement: &upward,
                ..sheared(0.5, 2.0)
            })
            .contains("no work")
        );
        assert!(
            refusal(ComplianceLimit {
                displacement: &SHEAR[..3],
                ..sheared(0.5, 2.0)
            })
            .contains("lattice")
        );
        assert!(
            refusal(ComplianceLimit {
                lame_mu: -8.0,
                ..sheared(0.5, 2.0)
            })
            .contains("stiffness")
        );
        assert!(
            refusal(ComplianceLimit {
                band: [0.5, 1.5],
                ..sheared(0.5, 2.0)
            })
            .contains("band")
        );
        assert!(refusal(sheared(0.0, 2.0)).contains("area"));
        assert!(refusal(sheared(0.5, -1.0)).contains("threshold"));
        assert!(refusal(sheared(0.5, f64::NAN)).contains("finite"));
    }
}
