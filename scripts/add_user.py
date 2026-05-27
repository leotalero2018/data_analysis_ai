# scripts/add_user.py
import argparse
import sys
from deep_agent.db.session import db_session
from deep_agent.auth.users import create_user, UserExistsError


def main() -> int:
    p = argparse.ArgumentParser(description="Create a user (invite-only signup).")
    p.add_argument("--email", required=True)
    p.add_argument("--password", required=True)
    p.add_argument("--name", default=None)
    args = p.parse_args()

    with db_session() as db:
        try:
            user = create_user(db, email=args.email, password=args.password, display_name=args.name)
            print(f"Created user {user.email} ({user.id})")
            return 0
        except UserExistsError:
            print(f"User {args.email} already exists.", file=sys.stderr)
            return 1


if __name__ == "__main__":
    sys.exit(main())
