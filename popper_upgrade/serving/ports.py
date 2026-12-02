import socket
from collections import namedtuple

ServingPorts = namedtuple("ServingPorts", "vllm usage stock")

SCAN_START = 8100
SCAN_STOP = 9000
BLOCK_SIZE = 3
BIND_HOSTS = ("127.0.0.1", "0.0.0.0")


class NoFreePorts(RuntimeError):
    pass


def port_free(port):
    for host in BIND_HOSTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                return False
    return True


def _block_free(ports):
    return all(port_free(port) for port in ports)


def choose_ports(model, skip=()):
    skipped = {tuple(ports) for ports in skip}
    preferred = ServingPorts(model["port"] - 1, model["port"], model["port"] + 1)
    if preferred not in skipped and _block_free(preferred):
        return preferred
    for base in range(SCAN_START, SCAN_STOP, BLOCK_SIZE):
        block = ServingPorts(base, base + 1, base + 2)
        if block not in skipped and _block_free(block):
            return block
    raise NoFreePorts(f"no free block of three ports between {SCAN_START} and {SCAN_STOP - 1} for {model['name']}")
