//! The mechanical transaction used by the coupled valve hosts.

use super::dynamic::{ApertureDrive, ApertureFrame, ApertureTrial, DynamicAperture};
#[cfg(feature = "resolved-spatial")]
use super::modal::{ModalAperture, ModalApertureFrame};
use super::paired::{PairedAperture, PairedTrial};
use crate::acoustic_realize::AcousticRealizeError;

/// Keep the pending trial with its owning wall until the connected acoustic
/// owners accept the complete candidate. Force slots are in owner order.
pub(super) trait ValveWall {
    type Trial;

    fn validate_wall_pressures(&self, pressures_pa: [f64; 2]) -> Result<(), AcousticRealizeError> {
        if pressures_pa == [0.0; 2] {
            Ok(())
        } else {
            Err(invalid(
                "spatial pressure inputs require original material modal ports",
            ))
        }
    }

    fn preview_wall(
        &self,
        drive: ApertureDrive,
        forces_n: &[f64],
        pressures_pa: [f64; 2],
    ) -> Result<Self::Trial, AcousticRealizeError>;

    fn wall_frame(trial: &Self::Trial) -> ApertureFrame;

    fn accept_wall(&mut self, trial: Self::Trial);
}

impl ValveWall for DynamicAperture {
    type Trial = ApertureTrial;

    fn preview_wall(
        &self,
        drive: ApertureDrive,
        forces_n: &[f64],
        pressures_pa: [f64; 2],
    ) -> Result<Self::Trial, AcousticRealizeError> {
        self.validate_wall_pressures(pressures_pa)?;
        let [force] = forces_n else {
            return Err(invalid("single-coordinate valve has no second force port"));
        };
        self.preview_step_with_force(drive, *force)
    }

    fn wall_frame(trial: &Self::Trial) -> ApertureFrame {
        trial.frame
    }

    fn accept_wall(&mut self, trial: Self::Trial) {
        self.accept_frame(trial);
    }
}

impl ValveWall for PairedAperture {
    type Trial = PairedTrial;

    fn preview_wall(
        &self,
        drive: ApertureDrive,
        forces_n: &[f64],
        pressures_pa: [f64; 2],
    ) -> Result<Self::Trial, AcousticRealizeError> {
        self.validate_wall_pressures(pressures_pa)?;
        let [left, right] = forces_n else {
            return Err(invalid("paired valve requires two force ports"));
        };
        self.preview(drive, [*left, *right])
    }

    fn wall_frame(trial: &Self::Trial) -> ApertureFrame {
        trial.frame.aperture
    }

    fn accept_wall(&mut self, trial: Self::Trial) {
        self.accept(trial);
    }
}

#[cfg(feature = "resolved-spatial")]
impl ValveWall for ModalAperture {
    type Trial = ModalApertureFrame;

    fn validate_wall_pressures(&self, pressures_pa: [f64; 2]) -> Result<(), AcousticRealizeError> {
        self.validate_pressures(pressures_pa)
    }

    fn preview_wall(
        &self,
        drive: ApertureDrive,
        forces_n: &[f64],
        pressures_pa: [f64; 2],
    ) -> Result<Self::Trial, AcousticRealizeError> {
        self.validate_wall_pressures(pressures_pa)?;
        let [left, right] = forces_n else {
            return Err(invalid("modal valve requires two force ports"));
        };
        self.preview_with_pressures(drive, [*left, *right], pressures_pa)
    }

    fn wall_frame(trial: &Self::Trial) -> ApertureFrame {
        trial.aperture
    }

    fn accept_wall(&mut self, trial: Self::Trial) {
        self.accept(&trial);
    }
}

fn invalid(what: &'static str) -> AcousticRealizeError {
    AcousticRealizeError::InvalidDescription { what }
}
