
from core.ui.pygame_viewer import _cli_overrides, main

if __name__ == "__main__":
    cli = _cli_overrides()
    main(
        world_overrides=cli.get("overrides"),
        episode=cli.get("episode"),
        window_title=cli.get("title"),
    )
