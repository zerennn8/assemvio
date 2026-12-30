"""Who may settle a "not sure" at the bench (assemvio/leads.py): add NAME, remove NAME, list."""
import sys
from getpass import getpass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from assemvio import leads  # noqa: E402


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        if args == ["list"]:
            print("\n".join(l["name"] for l in leads.load(leads.LEADS_JSON)) or "No leads yet.")
        elif len(args) == 2 and args[0] == "add":
            pin = getpass("PIN, 4 to 8 digits (not shown): ")
            if pin != getpass("Same PIN again: "):
                raise leads.LeadError("The PINs differ. Nothing was saved.")
            leads.add(args[1], pin, leads.LEADS_JSON)
            print(f"{args[1]} can now settle a \"not sure\": press O at the bench. Restart Assemvio if it is running.")
        elif len(args) == 2 and args[0] == "remove":
            leads.remove(args[1], leads.LEADS_JSON)
            print(f"{args[1]} is no longer a lead. Restart Assemvio if it is running.")
        else:
            print('usage: python scripts/leads.py add "NAME" | remove "NAME" | list')
            return 2
    except leads.LeadError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
