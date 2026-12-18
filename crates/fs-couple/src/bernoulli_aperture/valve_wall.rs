//! The mechanical transaction used by the coupled valve hosts.

use super::dynamic::{ApertureDrive, ApertureFrame, ApertureTrial, DynamicAperture};
#[cfg(feature = "resolved-spatial")]
use super::modal::{ModalAperture, ModalApertureFrame};
use super::paired::{PairedAperture, PairedTrial};
use crate::acoustic_realize::AcousticRealizeError;

fn reject_nonzero_wall_pressures(pressures_pa: [f64; 2]) -> Result<(), AcousticRealizeError> {
    if pressures_pa == [0.0; 2] {
        Ok(())
    } else {
        Err(invalid(
            "spatial pressure inputs require original material modal ports",
        ))
    }
}

impl DynamicAperture {
    pub(super) fn validate_wall_pressures(
        &self,
        pressures_pa: [f64; 2],
    ) -> Result<(), AcousticRealizeError> {
        reject_nonzero_wall_pressures(pressures_pa)
    }

    pub(super) fn preview_wall(
        &self,
        drive: ApertureDrive,
        forces_n: &[f64],
        pressures_pa: [f64; 2],
    ) -> Result<ApertureTrial, AcousticRealizeError> {
        self.validate_wall_pressures(pressures_pa)?;
        let [force] = forces_n else {
            return Err(invalid("single-coordinate valve has no second force port"));
        };
        self.preview_step_with_force(drive, *force)
    }

    pub(super) fn wall_frame(trial: &ApertureTrial) -> ApertureFrame {
        trial.frame
    }

    pub(super) fn accept_wall(&mut self, trial: ApertureTrial) {
        self.accept_frame(trial);
    }
}

impl PairedAperture {
    pub(super) fn validate_wall_pressures(
        &self,
        pressures_pa: [f64; 2],
    ) -> Result<(), AcousticRealizeError> {
        reject_nonzero_wall_pressures(pressures_pa)
    }

    pub(super) fn preview_wall(
        &self,
        drive: ApertureDrive,
        forces_n: &[f64],
        pressures_pa: [f64; 2],
    ) -> Result<PairedTrial, AcousticRealizeError> {
        self.validate_wall_pressures(pressures_pa)?;
        let [left, right] = forces_n else {
            return Err(invalid("paired valve requires two force ports"));
        };
        self.preview(drive, [*left, *right])
    }

    pub(super) fn wall_frame(trial: &PairedTrial) -> ApertureFrame {
        trial.frame.aperture
    }

    pub(super) fn accept_wall(&mut self, trial: PairedTrial) {
        self.accept(trial);
    }
}

#[cfg(feature = "resolved-spatial")]
impl ModalAperture {
    pub(super) fn validate_wall_pressures(
        &self,
        pressures_pa: [f64; 2],
    ) -> Result<(), AcousticRealizeError> {
        self.validate_pressures(pressures_pa)
    }

    pub(super) fn preview_wall(
        &self,
        drive: ApertureDrive,
        forces_n: &[f64],
        pressures_pa: [f64; 2],
    ) -> Result<ModalApertureFrame, AcousticRealizeError> {
        self.validate_wall_pressures(pressures_pa)?;
        let [left, right] = forces_n else {
            return Err(invalid("modal valve requires two force ports"));
        };
        self.preview_with_pressures(drive, [*left, *right], pressures_pa)
    }

    pub(super) fn wall_frame(trial: &ModalApertureFrame) -> ApertureFrame {
        trial.aperture
    }

    pub(super) fn accept_wall(&mut self, trial: ModalApertureFrame) {
        self.accept(&trial);
    }
}

fn invalid(what: &'static str) -> AcousticRealizeError {
    AcousticRealizeError::InvalidDescription { what }
}
