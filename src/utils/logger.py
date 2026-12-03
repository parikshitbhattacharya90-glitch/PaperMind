import logging
import sys


def get_logger(name: str) -> logging.Logger:                   # Returns a logger object that handles your logging for you
    logger = logging.getLogger(name)                           # Now we wll always get our one logger instance object , not a new one whenever we call it
    
    if logger.handlers:                                        # A handler handles where does the log messages go
        return logger                                          # This allows one to stop creating a new logger the moment Streamlit re runs its script       

    logger.setLevel(logging.INFO)                              # Sets the level for basic info
    handler = logging.StreamHandler(sys.stdout)                # Sets a handler to show data to terminal (stdout) only
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )                                                         # Standard log format
    handler.setFormatter(formatter)                           # Sets the formatter to handler
    
    logger.addHandler(handler)                               # Finally adding handler to logger
    logger.propagate = False                                 # Logs don't propagate to parent file's log handlers
    return logger



'''There are two main objects -- A LOGGER and a HANDLER

LOGGER get the kind of logs needful 
HANDLERS choose how to and where to send the logs'''
