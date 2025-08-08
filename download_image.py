from datasets import load_dataset
from PIL import Image

def download_sample_image():
    """
    Downloads a sample document image from the Hugging Face dataset hub.
    """
    try:
        # This is the dataset used in the Donut documentation
        dataset = load_dataset("hf-internal-testing/example-documents", split="test")
        # We'll use the second image, which is an invoice
        image = dataset[2]["image"]
        image.save("sample_document.png")
        print("Sample image downloaded successfully as sample_document.png")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    download_sample_image()
