import sys
import logging
import colorlog


def get_logger(name: str) -> logging.Logger:
    """
    获取统一的日志记录器，支持彩色控制台输出，仅输出到 stdout。

    Args:
        name (str): logger 的名称，默认为 'locomo'，确保全局唯一

    Returns:
        logging.Logger: 配置好的 logger 实例
    """
    logger = logging.getLogger(name)

    # 如果已经配置过 handler，直接返回（避免重复添加）
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # 防止传播到 root logger

    # 创建控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)

    # 彩色 formatter
    formatter = colorlog.ColoredFormatter(
        fmt="%(log_color)s%(asctime)s [%(levelname)s] %(name)s:%(lineno)d | %(message)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "red,bg_white",
        },
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger