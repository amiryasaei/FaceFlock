import multiprocessing as mp
import sys

from faceflock.frozen_runtime import bootstrap_frozen_process

bootstrap_frozen_process()

from faceflock.app import main

if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
