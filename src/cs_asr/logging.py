# Copyright (c) 2026, Thirawarit P.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared logging setup for the code-switching ASR-training scripts.

Configures a root logger that writes to stdout and to a per-session
``./logs/log-[datetime].txt`` file, using the project-mandated formatter
(asctime, levelname, name, lineno, message) with timestamps in the
Asia/Bangkok timezone.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

BANGKOK_TZ: ZoneInfo = ZoneInfo("Asia/Bangkok")
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
LOG_FORMAT: str = "%(asctime)s | %(levelname)s | %(name)s:%(lineno)d | %(message)s"


class BangkokFormatter(logging.Formatter):
    """A :class:`logging.Formatter` that renders timestamps in Asia/Bangkok."""

    def formatTime(  # noqa: N802 (matches logging.Formatter signature)
        self, record: logging.LogRecord, datefmt: Optional[str] = None
    ) -> str:
        """Render the record's creation time as an Asia/Bangkok timestamp.

        Args:
            record: The log record whose ``created`` time is formatted.
            datefmt: ``strftime`` format; falls back to :data:`DATE_FORMAT`.

        Returns:
            The formatted timestamp string in the Asia/Bangkok timezone.
        """
        dt: datetime = datetime.fromtimestamp(record.created, tz=BANGKOK_TZ)
        return dt.strftime(datefmt or DATE_FORMAT)


def setup_logging(log_dir: Path = Path("logs"), level: int = logging.INFO) -> Path:
    """Configure the root logger and return the path of the session log file.

    Installs a stdout :class:`~logging.StreamHandler` and a
    :class:`~logging.FileHandler` (both using :class:`BangkokFormatter`), replacing
    any handlers a library may have pre-installed so the project's format and log
    file take effect.

    Args:
        log_dir: Directory in which to create the per-session log file.
        level: Root logger level.

    Returns:
        Path to the created ``log-[datetime].txt`` file.

    Example:
        >>> from cs_asr.logging import setup_logging
        >>> log_file = setup_logging()  # writes ./logs/log-YYYYMMDD-HHMMSS.txt
        >>> import logging
        >>> logging.getLogger(__name__).info("ready")
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp: str = datetime.now(tz=BANGKOK_TZ).strftime("%Y%m%d-%H%M%S")
    log_file: Path = log_dir / f"log-{timestamp}.txt"

    formatter: BangkokFormatter = BangkokFormatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    root: logging.Logger = logging.getLogger()
    root.setLevel(level)
    # Clear any handlers a library (e.g. NeMo) may have already installed so our
    # formatter and log file take effect.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    stream_handler: logging.StreamHandler = logging.StreamHandler(stream=sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    file_handler: logging.FileHandler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    return log_file
