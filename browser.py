import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool


@tool
def read_webpage(url: str) -> str:
    """Read text from a public webpage URL."""

    try:

        if not url.startswith(("https://", "http://")):
            return "Invalid URL."

        response = requests.get(
            url,
            timeout=15,
            headers={
                "User-Agent": "StudyAssistant/1.0"
            }
        )

        response.raise_for_status()

        if "text/html" not in response.headers.get(
            "Content-Type", ""
        ):
            return "Unsupported content type."

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header"
        ]):
            tag.decompose()

        text = soup.get_text(
            separator="\n",
            strip=True
        )

        return f"Source: {url}\n\n{text[:10000]}"

    except Exception as error:

        return f"Browser error: {error}"


if __name__ == "__main__":

    url = input("Enter website URL: ")

    print(read_webpage.invoke(url))