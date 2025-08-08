from base_agent import BaseAgent
import json
import google.generativeai as genai

class MarketAgent(BaseAgent):
    def get_advice(self, user_query, market_data, policy_data):
        print("Using new market agent prompt with safety settings.")
        
        prompt = f"""
        You are a helpful and responsible AI market and finance advisor for Indian farmers, a part of the Agri-Voice Agent system.
        Your goal is to provide safe, accurate, and easy-to-understand information based on the provided data. Do not give direct financial advice or make promises. Instead, provide information on available resources and trends.

        The farmer's query is: "{user_query}"

        Here is the relevant market and policy data:
        Market Info:
        {json.dumps(market_data, indent=2)}
        
        Policy Info:
        {json.dumps(policy_data, indent=2)}

        Based on this, provide a safe and helpful response. Focus on explaining available options and market trends without making personal recommendations. If the query is about finances, provide information on the types of schemes and options that are available. Respond in English.
        """

        safety_settings = [
            {
                "category": "HARM_CATEGORY_HARASSMENT",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_HATE_SPEECH",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_NONE"
            },
        ]
        return self.generate_response(prompt, safety_settings=safety_settings)