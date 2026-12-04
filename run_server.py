"""SHM v4.0 FastAPI 入口 — 启动服务器"""
import uvicorn
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 加载API Key — 与Hermes共享同一个数据源
# 优先级: ①~/.hermes/.env(Hermes主配置) ②./.env(SHM本地)
for _env_file in [
    os.path.expanduser("~/.hermes/.env"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
]:
    if os.path.exists(_env_file):
        for line in open(_env_file):
            line = line.strip()
            if line and '=' in line and not line.startswith('#'):
                k, v = line.split('=', 1)
                if k in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY",
                         "ANTHROPIC_API_KEY", "KIMI_API_KEY",
                         "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
                    os.environ[k] = v  # SHM .env 优先，覆盖已有值

from api.app import create_app
from config.settings import load_settings


def main() -> None:
    """控制台入口：对应 pyproject 的 ``shm-server = "run_server:main"``。

    监听地址/端口取自 config/defaults.yaml（`api.host` 默认 127.0.0.1、`api.port`
    默认 8000），环境变量 `SHM_API__HOST` / `SHM_API__PORT` 覆盖（settings 层已
    映射）。裸机默认只监听 loopback；对外部署（Docker/compose）需显式
    `SHM_API__HOST=0.0.0.0`（见 docker-compose.yml）。
    """
    cfg = load_settings()
    app = create_app()
    # uvicorn 的 LOG_LEVELS 表只认小写键 ("info"/"warning"...)；
    # config/defaults.yaml 里 api.log_level 写作 "INFO" → 直接透传会 KeyError('INFO')
    # 使进程启动即崩（v6.28.0 run_server 改成读 yaml 后引入）。此处统一归一小写。
    uvicorn.run(
        app,
        host=cfg.api.host,
        port=cfg.api.port,
        log_level=str(cfg.api.log_level or "info").strip().lower(),
    )


if __name__ == "__main__":
    main()
