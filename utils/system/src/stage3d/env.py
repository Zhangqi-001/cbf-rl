"""Replace only the execution filter, preserving the SAC observation and plant."""
from src.stage3a.env import RecoveryEnv
from src.stage3c.safety import BackupFilter
from .safety import DynamicTerminalFilter


class FixedSACEnv(RecoveryEnv):
    def __init__(self, cfg, method):
        self.stage3d_method = method
        super().__init__(cfg, 'sac_common_filter', 'evaluation')

    def observe(self):
        if self.stage3d_method == 'stage3c_handover_reference':
            if type(self.safety) is not BackupFilter:
                self.safety = BackupFilter(self.cfg, self.navigator, self.goal, 'sac_handover_filter')
        elif not isinstance(self.safety, DynamicTerminalFilter):
            self.safety = DynamicTerminalFilter(self.cfg, self.navigator, self.goal, self.stage3d_method)
        return super().observe()
