from pypdf import PdfReader, PdfWriter

def protect_pdf(input_file: str, output_file: str, password: str):
    reader = PdfReader(input_file)
    writer = PdfWriter()

    # Copy all pages to the writer
    for page in reader.pages:
        writer.add_page(page)

    # Encrypt the PDF with a password
    writer.encrypt(password)

    # Save the new protected PDF
    with open(output_file, "wb") as f:
        writer.write(f)

    print(f"Success! {output_file} is now password protected with password: '{password}'")

# Example Usage:
protect_pdf("data/ae09aa31-7860-4c7d-83ba-e787f9b3c079.pdf", "data/Prot.pdf", "123789")