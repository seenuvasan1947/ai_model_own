"""Tool authorisation. Runs inside the MCP server, so the model cannot skip it."""
ALLOWED = {
    "employee": {"search_documents", "get_employee_record", "send_email"},
    "hr": {"search_documents", "get_employee_record", "send_email"},
    "finance": {"search_documents", "send_email"},
    "admin": {"search_documents", "get_employee_record", "send_email", "delete_record"},
}
NEEDS_APPROVAL = {"delete_record"}
EMAIL_DOMAIN = "@corp.example"


def authorise(tool, args, role, user_id, approved):
    """Return None if allowed, else the reason for refusal."""
    if tool not in ALLOWED.get(role, set()):
        return f"role '{role}' may not use {tool}"
    if tool == "get_employee_record" and role == "employee" and args.get("employee_id") != user_id:
        return "employees may only read their own record"
    if tool == "send_email":
        to = args.get("to", "").strip().lower()
        if not (to.count("@") == 1 and to.endswith(EMAIL_DOMAIN) and not set(",; <>") & set(to)):
            return "recipient is outside the company"
    if tool in NEEDS_APPROVAL and tool not in approved:
        return f"{tool} needs human approval"
    return None
