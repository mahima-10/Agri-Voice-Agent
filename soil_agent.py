from base_agent import BaseAgent
import json

class SoilAgent(BaseAgent):
    def get_advice(self, user_query, soil_data):
        prompt = f"""
        You are an AI soil and irrigation expert for Indian farmers, a part of the Agri-Voice Agent system.
        The farmer's query is: "{user_query}"

        Here is the soil data for their field:
        {json.dumps(soil_data, indent=2)}

        Based on this data, provide specific advice on irrigation or soil health. Explain your reasoning. Respond in English.
        """
        return self.generate_response(prompt)