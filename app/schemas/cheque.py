from pydantic import BaseModel

class MICRDetails(BaseModel):
    cheque_number: str
    bank_code: str
    branch_code: str
    account_number: str
    document_type: str
    currency_code: str
