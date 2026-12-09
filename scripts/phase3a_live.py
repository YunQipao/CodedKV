"""Thin entry point so spawned TCP nodes do not import the GPU runtime."""

if __name__ == "__main__":
    from scripts.phase3a_live_bench import main

    main()
