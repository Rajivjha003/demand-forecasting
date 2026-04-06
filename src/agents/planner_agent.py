import json
from pathlib import Path
from src.agents import llm_client

def get_planner_allocation(context_data: dict) -> str:
    """
    Calls the LLM to process demand forecasting model outputs and generate
    an actionable allocation plan and natural language justification, matching
    the exact final response structure with embedded JSON and plain text.
    """
    
    system_instruction = (
        "You are an expert AI demand planner and allocation engine. "
        "Your task is to take demand forecast inputs, inventory levels, and store context, "
        "and generate a final unified response exactly following the target structure. "
        "The response MUST contain valid JSON containing forecast_record, inventory_decision, "
        "and allocation_action, AND it MUST be immediately followed by a natural language summary "
        "and a final notification snippet.\n"
        "Ensure you DO NOT wrap your entire response inside a single JSON. Rather, output the JSON block, "
        "then the plain text block at the end as required."
    )
    
    prompt = f"""
    Based on the following context, please generate the Final Expected Response:

    [Context]
    {json.dumps(context_data, indent=2)}
    
    [Format requirement]
    The output should replicate the exact formatting, keys, and structure of the expected Final Response, 
    with values reflecting the provided context. Include the JSON block first, then the human explanation, 
    and finally the 'Notifcation will go like:' section.
    """
    
    # We use invoke from the local LLM client which uses the new Gemini model
    # and has response_mime_type="text/plain" so it correctly handles the mixed JSON/text output.
    response_text, metrics = llm_client.invoke(prompt=prompt, system_instruction=system_instruction)
    
    return response_text

if __name__ == "__main__":
    # Test execution snippet to demonstrate we achieved the target goal
    sample_context = {
        "sku": "JNS-DK-BLUE-001",
        "store": "STORE-MUM-0042",
        "current_stock": 68,
        "predicted_demand_p50": 44,
        "recommended_order": 22
    }
    result = get_planner_allocation(sample_context)
    print(result)
