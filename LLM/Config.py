


taxonomy_flat=[
"General Info request (no legitimation needed)-Support on technical issues"
,"General Info request (no legitimation needed)-Request info term & conditions loan"
,"General Info request (no legitimation needed)-Additional questions other category"

,"Individual Info request: e.g. open loan amount, next installment, duration/maturity, etc-Loan details given"
,"Individual Info request: e.g. open loan amount, next installment, duration/maturity, etc-Loan details given and overlap other main call reason"
,"Individual Info request: e.g. open loan amount, next installment, duration/maturity, etc-Not solved and transferred, request to send question by email."

,"Documents request (contract, car document, etc)-Details needed during onboarding"
,"Documents request (contract, car document, etc)-Copy of documents regarding existing loan"
,"Documents request (contract, car document, etc)-Not solved and transferred, request to send question by email." #svm

,"Customer data change (name, adress, IBAN of reference account, etc)-Details cust. Or loan changed"
,"Customer data change (name, adress, IBAN of reference account, etc)-Request not possible" #svm
,"Customer data change (name, adress, IBAN of reference account, etc)-Additional questions other category"

,"Contract data change (payment date, maturity, payment pause, etc)-Outstanding balance"
,"Contract data change (payment date, maturity, payment pause, etc)-Request of a copy of contract" #svm
,"Contract data change (payment date, maturity, payment pause, etc)-Request for new application/finance"

,"Simulation of early cancellation-New request"
,"Simulation of early cancellation-General information about early cancellation"
,"Simulation of early cancellation-Additional questions about the simulation" #svm

,"Processing of early cancellation-Questions about BKR/CKP (registration removed)"
,"Processing of early cancellation-Customer wants confirmation or car papers"
,"Processing of early cancellation-Customer wants confirmation by letter of contract being paid"

,"New / Forgotten credentials-Homebanking"
,"New / Forgotten credentials-Mastercard mailing"
,"New / Forgotten credentials-Commercial mailing" #svm

,"Cash Call / money transfer (not in all countries)-Cash Call / money transfer (not in all countries)"

,"Insurance related questions / changes-Insurance related questions / changes" #svm

,"Wrong allocation of question, transferred-Wrong allocation of question, transferred"

,"Others-Others"
]

taxonomy_hierarchical={
"General Info request (no legitimation needed)": ["Support on technical issues"
                                                  , "Request info term & conditions loan"
                                                  , "Additional questions other category"]

,"Individual Info request: e.g. open loan amount, next installment, duration/maturity, etc": ["Loan details given"
                                                                                              ,"Loan details given and overlap other main call reason"
                                                                                              ,"Not solved and transferred, request to send question by email."]

,"Documents request (contract, car document, etc)": ["Details needed during onboarding"
,"Copy of documents regarding existing loan"
,"Not solved and transferred, request to send question by email."]

,"Customer data change (name, adress, IBAN of reference account, etc)": ["Details cust. Or loan changed"
,"Request not possible"
,"Additional questions other category"]

,"Contract data change (payment date, maturity, payment pause, etc)": ["Outstanding balance"
,"Request of a copy of contract"
,"Request for new application/finance"]

,"Simulation of early cancellation": ["New request"
,"General information about early cancellation"
,"Additional questions about the simulation"]

,"Processing of early cancellation": ["Questions about BKR/CKP (registration removed)"
,"Customer wants confirmation or car papers"
,"Customer wants confirmation by letter of contract being paid"]

,"New / Forgotten credentials": ["Homebanking"
,"Mastercard mailing"
,"Commercial mailing"]

,"Cash Call / money transfer (not in all countries)": ["Cash Call / money transfer (not in all countries)"]

,"Insurance related questions / changes": ["Insurance related questions / changes"]

,"Wrong allocation of question, transferred": ["Wrong allocation of question, transferred"]

,"Others": ["Others"]
}

 