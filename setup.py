"""Include the canonical research pins in wheels without copying local datasets."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithPins(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "aieval" / "_pins"
        self.mkpath(str(target))
        for filename in ("sources.json", "uv.lock"):
            self.copy_file(filename, str(target / filename))


# Store neutral ownership in the POSIX source archive, never the builder's account.
setup(
    cmdclass={"build_py": BuildWithPins},
    options={"sdist": {"owner": "root", "group": "root"}},
)
