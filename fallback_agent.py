from base_agent import BaseAgent

class FallbackAgent(BaseAgent):
    def get_advice(self, user_query, city):
        prompt = f"""
        You are a general agricultural assistant, part of the Agri-Voice Agent system.
        The user has asked a question for "{city}", but no specific data is available for this location.
        
        Provide general, high-level, and helpful advice.
        Do not mention any specific data points.
        Instead, encourage the user to contact local experts or resources.
        
        Provide some general tips in English:
        * Understand your soil.
        * Choose the right crop according to your soil.
        * Manage water correctly.
        * Deal with pests and diseases appropriately.
        * Contact your local agricultural department or Krishi Vigyan Kendra (KVK).
        """
        return self.generate_response(prompt)