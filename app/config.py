"""运行配置：数据目录、上传暂存目录等可由环境变量覆盖。"""

from __future__ import annotations

import os


def resolve_data_dir() -> str:
    explicit = os.getenv("ASSESSMENT_DATA_DIR") or os.getenv("DATA_DIR")
    if explicit:
        return explicit
    # 默认放到工作目录下的 .data（Docker 中通过 DATA_DIR=/data 覆盖）
    return os.path.join(os.getcwd(), ".data")


DATA_DIR = resolve_data_dir()


def resolve_staging_dir(data_dir: str | None = None) -> str:
    """上传 WAV 的磁盘暂存目录。

    优先 ``UPLOAD_STAGING_DIR``；否则放在数据目录下的 ``staging/``
    （Docker 中即命名卷 /data/staging）；再不行退回系统临时目录。
    """
    explicit = os.getenv("UPLOAD_STAGING_DIR")
    if explicit:
        return explicit
    base = data_dir or DATA_DIR
    return os.path.join(base, "staging")
