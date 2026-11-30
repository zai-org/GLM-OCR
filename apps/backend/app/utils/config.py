"""
应用配置管理
"""
from pydantic_settings import BaseSettings
from typing import Literal, Optional
from pathlib import Path


class Settings(BaseSettings):
    """应用配置"""

    # 基础配置
    APP_NAME: str = "OCR Task System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # 数据库配置
    DATABASE_URL: str = "sqlite+aiosqlite:///./tasks.db"

    # 输出目录
    OUTPUT_DIR: str = "./data"

    # OCR服务配置
    # 上传接口允许请求方自带 custom_url 指定 OCR 服务地址，该地址由请求方控制，
    # 默认只允许公网目标；私有化部署把服务放在内网时，再显式打开下面的开关。
    ALLOW_PRIVATE_OCR_URL: bool = False
    # 默认校验证书；自签名证书的内网部署可显式关闭（LAYOUT_OCR_VERIFY_SSL=false）。
    LAYOUT_OCR_VERIFY_SSL: bool = True

    # Worker配置
    RUN_WORKERS: bool = True
    WORKER_COUNT: int = 5
    WORKER_POLL_INTERVAL: int = 5  # 秒
    TASK_TIMEOUT: int = 3600  # 秒（1小时）

    # 任务配置
    MAX_QUEUE_SIZE: int = 100
    MAX_CONCURRENT_TASKS: int = 5
    DEFAULT_MAX_RETRIES: int = 3
    DEFAULT_RETRY_DELAY: int = 60  # 秒

    # 清理配置
    CLEANUP_INTERVAL: int = 300  # 秒（5分钟）
    OLD_TASK_DAYS: int = 30  # 天

    # 恢复配置
    RECOVERY_INTERVAL: int = 3600  # 秒（1小时）

    # 监控配置
    METRICS_ENABLED: bool = True
    METRICS_INTERVAL: int = 60  # 秒

    # 日志配置
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Optional[str] = None
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    environment: Literal["development", "testing", "production"] = "development"

    class Config:
        env_file = ".env"
        case_sensitive = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 确保输出目录存在
        Path(self.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


# 创建全局配置实例
settings = Settings()
