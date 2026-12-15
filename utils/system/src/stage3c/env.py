"""Replace only the safety layer; preserve base SAC observation/physics/reward."""
from src.stage3a.env import RecoveryEnv
from .safety import BackupFilter


class FixedSACEnv(RecoveryEnv):
    def __init__(self, cfg, method):
        self.stage3c_method = method
        super().__init__(cfg, 'sac_common_filter', 'evaluation')

    def observe(self):
        if self.stage3c_method != 'sac_old_filter' and not isinstance(self.safety, BackupFilter):
            self.safety = BackupFilter(self.cfg, self.navigator, self.goal, self.stage3c_method)
        return super().observe()
