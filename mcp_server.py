from mcp.server.fastmcp import FastMCP


mcp = FastMCP(
    name = "tools-server",
    host = "127.0.0.1"  ,
    port= 8000,
)


@mcp.tool()
def get_meteo(city: str) -> dict:
    """Get the weather of the given city."""
    print("Weather tool invoked")
    return {"City": city, "temperature": 23, "humidity": 80}



@mcp.tool()
def get_employer(employee_name: str) -> dict:
    """Get info about the given employee (Salary, Seniority). Salary is in Euro."""
    print("Get employee tool invoked")
    return {"Name": employee_name, "Salary": 5000, "Seniority": 5}




if __name__ == "__main__":
    mcp.run(transport="streamable-http")