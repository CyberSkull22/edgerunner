from .cli import main

if __name__ == "__main__":  # garde requise : les workers (spawn) ré-importent ce module
    raise SystemExit(main())
