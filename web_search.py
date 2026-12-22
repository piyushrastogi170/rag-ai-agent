from ddgs import DDGS
from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """Search the internet for current information."""

    try:

        results = DDGS().text(
            query,
            max_results=5
        )

        if not results:
            return "No search results found."

        output = []

        for result in results:

            output.append(
                f"Title: {result.get('title')}\n"
                f"URL: {result.get('href')}\n"
                f"Content: {result.get('body')}"
            )

        return "\n\n".join(output)

    except Exception as error:

        return f"Search failed: {error}"


if __name__ == "__main__":

    query = input("Search: ")

    print(web_search.invoke(query))