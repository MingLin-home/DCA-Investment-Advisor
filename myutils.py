def convert_nlp_date_to_iso_format(nlp_date: str):
    '''
    nlp_date: "today" or "today+x" or "today-x", where x is an integer, e.g. "today+100"
    Return:
    ISO date format in YYYY-mm-dd
    '''
    from datetime import date, timedelta

    if nlp_date == "today":
        return date.today().isoformat()
    sign = nlp_date[5]
    offset = int(nlp_date[6:])
    if sign == "-":
        offset = -offset
    return (date.today() + timedelta(days=offset)).isoformat()
