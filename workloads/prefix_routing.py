from mini_platform.request import make_request


ONLINE_TABLE_A = (
    "You are a helpful assistant. Answer questions based on the following table.\n"
    "# Table A\n"
    "| Name | Age | Job |\n"
    "|---|---:|---|\n"
    "| John Doe | 29 | Engineer |\n"
    "| Jane Smith | 34 | Doctor |\n"
    "| Alice Johnson | 27 | Teacher |\n"
    "| Bob Brown | 45 | Artist |\n"
) * 20

ONLINE_TABLE_B = (
    "You are a helpful assistant. Answer questions based on the following table.\n"
    "# Table B\n"
    "| Name | Age | Job |\n"
    "|---|---:|---|\n"
    "| Carol White | 31 | Scientist |\n"
    "| Dave Green | 28 | Lawyer |\n"
    "| Emma Black | 40 | Musician |\n"
    "| Frank Blue | 37 | Chef |\n"
) * 20

ONLINE_TABLE_C = (
    "You are a helpful assistant. Answer questions based on the following table.\n"
    "# Table C\n"
    "| Name | Age | Job |\n"
    "|---|---:|---|\n"
    "| Grace Yellow | 50 | Engineer |\n"
    "| Henry Violet | 32 | Artist |\n"
    "| Irene Orange | 26 | Scientist |\n"
    "| Jack Indigo | 38 | Teacher |\n"
) * 20

SIM_TABLE_A = (
    "You are a helpful assistant.\n"
    "# Table A\n"
    "John Doe is 29.\n"
    "Jane Smith is 34.\n"
)
SIM_TABLE_B = (
    "You are a helpful assistant.\n"
    "# Table B\n"
    "Alice Johnson is 27.\n"
    "Bob Brown is 45.\n"
)
SIM_TABLE_C = (
    "You are a helpful assistant.\n"
    "# Table C\n"
    "Carol White is 31.\n"
    "Dave Green is 28.\n"
)


def build_online_requests(tokenizer):
    return [
        make_request(0, tokenizer, ONLINE_TABLE_A, "Question: what is the age of John Doe? Answer only the age: "),
        make_request(1, tokenizer, ONLINE_TABLE_A, "Question: what is the age of Jane Smith? Answer only the age: "),
        make_request(2, tokenizer, ONLINE_TABLE_B, "Question: what is the age of Carol White? Answer only the age: "),
        make_request(3, tokenizer, ONLINE_TABLE_A, "Question: what is the age of Bob Brown? Answer only the age: "),
        make_request(4, tokenizer, ONLINE_TABLE_C, "Question: what is the age of Grace Yellow? Answer only the age: "),
        make_request(5, tokenizer, ONLINE_TABLE_B, "Question: what is the age of Dave Green? Answer only the age: "),
        make_request(6, tokenizer, ONLINE_TABLE_A, "Question: what is the age of Alice Johnson? Answer only the age: "),
        make_request(7, tokenizer, ONLINE_TABLE_C, "Question: what is the age of Henry Violet? Answer only the age: "),
        make_request(8, tokenizer, ONLINE_TABLE_B, "Question: what is the age of Emma Black? Answer only the age: "),
        make_request(9, tokenizer, ONLINE_TABLE_A, "Question: what is the age of John Doe? Answer only the age: "),
    ]


def build_simulation_requests(tokenizer):
    return [
        make_request(0, tokenizer, SIM_TABLE_A, "Question: what is the age of John Doe? Answer only the age: "),
        make_request(1, tokenizer, SIM_TABLE_A, "Question: what is the age of Jane Smith? Answer only the age: "),
        make_request(2, tokenizer, SIM_TABLE_B, "Question: what is the age of Alice Johnson? Answer only the age: "),
        make_request(3, tokenizer, SIM_TABLE_A, "Question: what is the age of John Doe? Answer only the age: "),
        make_request(4, tokenizer, SIM_TABLE_C, "Question: what is the age of Carol White? Answer only the age: "),
        make_request(5, tokenizer, SIM_TABLE_B, "Question: what is the age of Bob Brown? Answer only the age: "),
        make_request(6, tokenizer, SIM_TABLE_A, "Question: what is the age of Jane Smith? Answer only the age: "),
        make_request(7, tokenizer, SIM_TABLE_C, "Question: what is the age of Dave Green? Answer only the age: "),
        make_request(8, tokenizer, SIM_TABLE_B, "Question: what is the age of Alice Johnson? Answer only the age: "),
        make_request(9, tokenizer, SIM_TABLE_A, "Question: what is the age of John Doe? Answer only the age: "),
    ]
