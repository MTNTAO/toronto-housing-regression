import docx
import os

def read_docx(file_path):
    doc = docx.Document(file_path)
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
    return '\n'.join(full_text)

if __name__ == "__main__":
    path = r"d:\my_app\housing_project\Project 1 Toronto Housing Regression Spec.docx"
    print(read_docx(path))
