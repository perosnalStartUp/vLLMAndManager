from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run(
        "adapter_manager.app:create_app_from_env",
        factory=True,
        host="0.0.0.0",  # noqa: S104 - deployment networking restricts container ingress.
        port=8080,
        workers=1,
        access_log=False,
    )


if __name__ == "__main__":
    main()
