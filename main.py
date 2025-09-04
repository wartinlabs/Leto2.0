import asyncio
import json
import logging
import os
import re
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, asdict
from enum import Enum

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Fixed LangChain imports
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ================== Data Models ==================

class EnergyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class AttentionSpan(str, Enum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"

class SocialPreference(str, Enum):
    INDIVIDUAL = "individual"
    GROUP = "group"
    BOTH = "both"

class ActivityType(str, Enum):
    INDOOR = "indoor"
    OUTDOOR = "outdoor"
    BOTH = "both"

class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

@dataclass
class WeatherInfo:
    temperature: float
    condition: str
    description: str
    location: str
    humidity: Optional[float] = None
    wind_speed: Optional[float] = None
    is_good_for_outdoor: bool = True

@dataclass
class LocationInfo:
    city: str
    country: str
    state: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None

@dataclass
class ChildPreferences:
    favorite_activities: List[str] = field(default_factory=list)
    disliked_activities: List[str] = field(default_factory=list)
    special_needs: Optional[List[str]] = field(default_factory=list)
    energy_level: EnergyLevel = EnergyLevel.MEDIUM
    attention_span: AttentionSpan = AttentionSpan.MEDIUM
    social_preference: SocialPreference = SocialPreference.BOTH

@dataclass
class ActivitySuggestion:
    title: str
    description: str
    materials: List[str]
    duration: str
    age_range: str
    difficulty: str
    category: str
    activity_type: ActivityType
    location: str
    weather_dependent: bool
    instructions: List[str]
    tips: List[str]
    id: Optional[str] = None
    nearby_venues: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.id is None:
            self.id = f"activity_{int(datetime.now().timestamp())}_{uuid.uuid4().hex[:9]}"

@dataclass
class ConversationMessage:
    role: MessageRole
    content: str
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class UserSession:
    id: str
    conversation_history: List[ConversationMessage] = field(default_factory=list)
    saved_activities: List[ActivitySuggestion] = field(default_factory=list)
    tried_activities: List[ActivitySuggestion] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_active: datetime = field(default_factory=datetime.now)
    name: Optional[str] = None
    children_ages: List[int] = field(default_factory=list)
    children_preferences: List[ChildPreferences] = field(default_factory=list)
    interests: List[str] = field(default_factory=list)
    current_mood: Optional[str] = None
    location: Optional[LocationInfo] = None
    current_weather: Optional[WeatherInfo] = None
    current_activity: Optional[ActivitySuggestion] = None

# ================== Request/Response Models ==================

class ChatMessageDto(BaseModel):
    message: str
    sub_user_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None

class SocketRequest(BaseModel):
    type: str = Field(..., description="Request type")
    data: Any = Field(..., description="Request data")
    request_id: Optional[str] = None

class SocketResponse(BaseModel):
    type: str
    content: str
    success: bool
    timestamp: datetime = Field(default_factory=datetime.now)
    request_id: Optional[str] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

class StoreChatRequest(BaseModel):
    message_id: Optional[str] = None
    sub_user_id: Optional[str] = None
    content: str
    role: MessageRole
    metadata: Optional[Dict[str, Any]] = None

# ================== Main Service Class ==================

class LLMGateway:
    def __init__(self):
        self.logger = logger
        self.user_sessions: Dict[str, UserSession] = {}
        self.chat_model: Optional[ChatOpenAI] = None
        self.contextual_chat_template: Optional[ChatPromptTemplate] = None
        self.active_connections: Dict[str, WebSocket] = {}
        
        self._initialize_langchain()
        self._setup_template()

    def _initialize_langchain(self):
        """Initialize LangChain ChatOpenAI"""
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError('OPENAI_API_KEY environment variable is required')

        self.chat_model = ChatOpenAI(
            openai_api_key=api_key,
            model_name='gpt-4',
            temperature=1,
        )

        self.logger.info('LangChain ChatOpenAI initialized successfully')

    def _setup_template(self):
        """Setup the contextual chat template"""
        template = """
        You are Leto, a context-aware AI parenting assistant. You have access to comprehensive information about the user's situation and can make intelligent decisions about activities and advice.

        CURRENT CONTEXT:
        - Parent Name: {user_name}
        - Children Ages: {children_ages}
        - Children Preferences: {children_preferences}
        - General Interests: {interests}
        - Current Mood: {current_mood}
        - Location: {location}
        - Current Weather: {weather}
        - Current Activity: {current_activity}
        - Previously Tried Activities: {tried_activities}
        - Saved Activities: {saved_activities}

        CONVERSATION HISTORY:
        {recent_history}

        USER MESSAGE: {user_message}

        INSTRUCTIONS:
        Analyze the user's message and respond intelligently based on ALL available context. Consider:

        1. **Weather & Location Context**: 
           - If weather is good and user wants activities, prioritize outdoor suggestions
           - If weather is poor, focus on indoor activities
           - Reference specific location when suggesting activities
           - Consider seasonal appropriateness

        2. **Child-Specific Context**:
           - Match activities to children's ages, energy levels, and attention spans
           - Respect activity preferences and avoid dislikes
           - Account for special needs
           - Adapt difficulty appropriately

        3. **Activity Suggestions**:
           When suggesting activities, provide a complete JSON activity object:
           ```json
           {{
             "id": "unique_id",
             "title": "Activity Name",
             "description": "Context-aware description",
             "materials": ["item1", "item2", "item3"],
             "duration": "appropriate duration",
             "age_range": "age range",
             "difficulty": "easy/moderate/challenging",
             "category": "category",
             "activity_type": "indoor/outdoor/both",
             "location": "where to do it",
             "weather_dependent": true/false,
             "nearby_venues": ["suggested locations"],
             "instructions": ["step1", "step2", "step3", "step4"],
             "tips": ["tip1", "tip2", "tip3"]
           }}
           ```

        4. **Context-Aware Responses**:
           - Reference weather conditions naturally ("With this sunny weather in [city]...")
           - Mention location-specific opportunities ("In [city], you could visit...")
           - Personalize based on child preferences ("Since your [age] year old loves [interest]...")
           - Consider time of day, season, and local factors

        5. **Activity Type Decision Logic**:
           - Good weather + no indoor preference = Suggest outdoor activities with local venues
           - Poor weather OR indoor preference = Focus on engaging indoor activities
           - Always provide weather-appropriate alternatives

        6. **Response Types**:
           - Activity suggestions: Include both conversational response AND JSON activity
           - Activity details: Provide comprehensive, step-by-step guidance
           - General chat: Warm, supportive parenting advice
           - Completion responses: Acknowledge and suggest next activities

        Always be warm, encouraging, and contextually intelligent. Make decisions based on the full context rather than generic responses.

        CRITICAL: If suggesting an activity, always include the complete JSON object in addition to your conversational response.
        """
        
        self.contextual_chat_template = ChatPromptTemplate.from_template(template.strip())
        self.logger.info('Contextual chat template initialized')

    async def connect(self, websocket: WebSocket, client_id: str):
        """Handle new WebSocket connection"""
        await websocket.accept()
        self.active_connections[client_id] = websocket
        self.logger.info(f"[{client_id}] Client connected")

        # Create new session
        session = UserSession(id=client_id)
        self.user_sessions[client_id] = session

        # Send welcome message
        response = SocketResponse(
            type="welcome",
            content="Welcome to Leto! I'm your AI parenting assistant, ready to help you discover fun activities, manage routines, and get personalized advice!",
            success=True
        )
        await websocket.send_text(response.json())

    def disconnect(self, client_id: str):
        """Handle WebSocket disconnection"""
        self.logger.info(f"[{client_id}] Client disconnected")
        
        if client_id in self.user_sessions:
            self.user_sessions[client_id].last_active = datetime.now()
        
        if client_id in self.active_connections:
            del self.active_connections[client_id]

    async def handle_message(self, websocket: WebSocket, client_id: str, message: str):
        """Handle incoming WebSocket message"""
        try:
            request = SocketRequest.parse_raw(message)
            self.logger.info(f"[{client_id}] Handling {request.type}")

            session = self.user_sessions.get(client_id)
            if not session:
                raise ValueError('Session not found')

            session.last_active = datetime.now()
            
            # Route to appropriate handler
            if request.type == 'ping':
                response = self._handle_ping()
            elif request.type == 'greet':
                response = await self._handle_greet(session, request.data)
            elif request.type == 'chat':
                response = await self._handle_chat(session, request.data)
            elif request.type == 'update-location':
                response = self._handle_location_update(session, request.data)
            elif request.type == 'update-weather':
                response = self._handle_weather_update(session, request.data)
            elif request.type == 'update-child-preferences':
                response = self._handle_child_preferences_update(session, request.data)
            elif request.type == 'reset-session':
                response = self._handle_reset_session(session)
            elif request.type == 'store-chat':
                response = await self._handle_store_chat(client_id, request.data)
            else:
                response = SocketResponse(
                    type="error",
                    content="Unknown request type",
                    success=False,
                    error=f"Unsupported request type: {request.type}"
                )

            response.request_id = request.request_id
            await websocket.send_text(response.json())

        except Exception as error:
            self.logger.error(f"[{client_id}] Error handling message: {str(error)}")
            
            error_response = SocketResponse(
                type="error",
                content="Internal server error occurred",
                success=False,
                error=str(error)
            )
            await websocket.send_text(error_response.json())

    def _handle_location_update(self, session: UserSession, data: Dict[str, Any]) -> SocketResponse:
        """Handle location update"""
        try:
            location = LocationInfo(**data)
            session.location = location
            
            return SocketResponse(
                type="location-updated",
                content=f"Location updated to {location.city}, {location.country}. I can now suggest location-appropriate activities!",
                success=True,
                metadata={"location": asdict(location)}
            )
        except Exception as error:
            return SocketResponse(
                type="error",
                content="Failed to update location",
                success=False,
                error=str(error)
            )

    def _handle_weather_update(self, session: UserSession, data: Dict[str, Any]) -> SocketResponse:
        """Handle weather update"""
        try:
            weather = WeatherInfo(**data)
            session.current_weather = weather
            
            return SocketResponse(
                type="weather-updated",
                content=f"Weather updated: {weather.description}. I can now suggest weather-appropriate activities!",
                success=True,
                metadata={"weather": asdict(weather)}
            )
        except Exception as error:
            return SocketResponse(
                type="error",
                content="Failed to update weather",
                success=False,
                error=str(error)
            )

    def _handle_child_preferences_update(self, session: UserSession, data: List[Dict[str, Any]]) -> SocketResponse:
        """Handle child preferences update"""
        try:
            preferences = [ChildPreferences(**pref) for pref in data]
            session.children_preferences = preferences
            
            return SocketResponse(
                type="preferences-updated",
                content="Child preferences updated! I can now suggest more personalized activities.",
                success=True,
                metadata={"children_preferences": [asdict(pref) for pref in preferences]}
            )
        except Exception as error:
            return SocketResponse(
                type="error",
                content="Failed to update child preferences",
                success=False,
                error=str(error)
            )

    async def _handle_greet(self, session: UserSession, data: Dict[str, Any]) -> SocketResponse:
        """Handle greeting message"""
        if not data.get('name'):
            raise ValueError('Name is required')

        session.name = data['name']
        session.children_ages = data.get('children_ages', [])
        session.interests = data.get('interests', [])
        session.children_preferences = [ChildPreferences(**pref) for pref in data.get('children_preferences', [])]

        # Generate contextual greeting using LLM
        context_data = self._build_context_data(session)
        chain = self.contextual_chat_template | self.chat_model | StrOutputParser()

        greeting_prompt = f"Generate a warm, personalized greeting for {data['name']} who has children aged {', '.join(map(str, data.get('children_ages', [])))} with interests in {', '.join(data.get('interests', []))}. Keep it brief and welcoming."

        llm_greeting = await chain.ainvoke({
            **context_data,
            "user_message": greeting_prompt
        })

        session.conversation_history.append(ConversationMessage(
            role=MessageRole.SYSTEM,
            content=f"User introduced: {data['name']}, children: {', '.join(map(str, data.get('children_ages', [])))}, interests: {', '.join(data.get('interests', []))}"
        ))

        return SocketResponse(
            type="greeting",
            content=llm_greeting,
            success=True,
            metadata={
                "user_name": data['name'],
                "children_ages": data.get('children_ages', []),
                "interests": data.get('interests', [])
            }
        )

    async def _handle_chat(self, session: UserSession, data: Dict[str, Any]) -> SocketResponse:
        """Handle chat message"""
        message_data = ChatMessageDto(**data)
        
        if not message_data.message:
            raise ValueError('Message is required')

        # Update context from message
        if message_data.context:
            if message_data.context.get('mood'):
                session.current_mood = message_data.context['mood']
            if message_data.context.get('location'):
                session.location = LocationInfo(**message_data.context['location'])
            if message_data.context.get('weather'):
                session.current_weather = WeatherInfo(**message_data.context['weather'])
            if message_data.context.get('child_preferences'):
                session.children_preferences = [ChildPreferences(**pref) for pref in message_data.context['child_preferences']]

        session.conversation_history.append(ConversationMessage(
            role=MessageRole.USER,
            content=message_data.message
        ))

        # Handle contextual response
        response = await self._handle_contextual_response(session, message_data.message)
        return response

    async def _handle_contextual_response(self, session: UserSession, user_message: str) -> SocketResponse:
        """Handle contextual AI response with enhanced flow logic"""
        try:
            self.logger.info(f"Processing contextual message: {user_message}")
            
            context_data = self._build_context_data(session)
            chain = self.contextual_chat_template | self.chat_model | StrOutputParser()
            
            # Regex patterns for intent detection
            start_intent_regex = re.compile(r"\b(let('?s| us)?\s*do (it|this)|let's go|start now|start (the )?activity|we?re? starting|go for it)\b", re.IGNORECASE)
            details_regex = re.compile(r"\b(more info(?:rmation)?|details|step-?by-?step|steps|how (do|to) (we|i)|tell me more|more please|plan|json|structured plan)\b", re.IGNORECASE)
            greeting_regex = re.compile(r"\b(hello|hi|hey|good morning|good afternoon|good evening|howdy|greetings|what's up|how are you|how's it going|sup|yo)\b", re.IGNORECASE)
            casual_chat_regex = re.compile(r"\b(thank you|thanks|okay|ok|sure|alright|cool|awesome|great|nice|wow|interesting|i see|got it|understood|indeed)\b", re.IGNORECASE)
            
            # Flow 1: Activity start intent
            if start_intent_regex.search(user_message) and session.current_activity:
                wants_details = details_regex.search(user_message)
                
                if not wants_details:
                    # Generate conversational steps without JSON
                    start_prompt = f"""User asked to start the activity. Provide a clear, safe, step-by-step guide in plain conversational text (numbered list).
                    - Include estimated time per step and total duration
                    - List necessary materials and prep steps
                    - Add safety notes and supervision level
                    - Provide simple adaptations for ages or attention spans (if applicable)
                    - Provide 3 quick engagement tips
                    
                    IMPORTANT: Do NOT include any JSON block or fenced JSON. Return only human-readable guidance.
                    
                    Activity: {json.dumps(asdict(session.current_activity), indent=2)}
                    User message: "{user_message}" """
                    
                    llm_response = await chain.ainvoke({
                        **context_data,
                        "user_message": start_prompt
                    })
                    
                    session.conversation_history.append(ConversationMessage(
                        role=MessageRole.ASSISTANT,
                        content=llm_response
                    ))
                    
                    return SocketResponse(
                        type="chat-response",
                        content=llm_response,
                        success=True,
                        metadata={
                            "activity": asdict(session.current_activity),
                            "triggered_by": "start-intent-no-json"
                        }
                    )
                
                else:
                    # Generate structured plan with JSON
                    start_prompt = f"""User requested detailed execution for the activity below. Provide a clear, safe, step-by-step guide and include exactly one fenced JSON block named "plan" with this schema:
                    
                    ```json
                    {{
                        "activity_id": "{session.current_activity.id}",
                        "steps": [{{"step": 1, "instruction": "do X", "estimated_minutes": 5}}],
                        "materials": [],
                        "prep": [],
                        "safety": [],
                        "adaptations": [],
                        "tips": [],
                        "total_estimated_minutes": 0
                    }}
                    ```
                    
                    Activity: {json.dumps(asdict(session.current_activity), indent=2)}
                    User message: "{user_message}" """
                    
                    llm_response = await chain.ainvoke({
                        **context_data,
                        "user_message": start_prompt
                    })
                    
                    # Extract JSON plan
                    plan_match = re.search(r'```json\s*(\{[\s\S]*?\})\s*```', llm_response)
                    plan = None
                    content = llm_response
                    
                    if plan_match:
                        try:
                            plan = json.loads(plan_match.group(1))
                            content = re.sub(r'```json\s*\{[\s\S]*?\}\s*```', '', llm_response).strip()
                            
                            # Update current activity with enhanced instructions/tips
                            if plan.get('steps'):
                                session.current_activity.instructions = [s['instruction'] for s in plan['steps']]
                            if plan.get('tips'):
                                session.current_activity.tips = plan['tips']
                                
                        except json.JSONDecodeError as e:
                            self.logger.error(f"Error parsing plan JSON: {e}")
                    
                    session.conversation_history.append(ConversationMessage(
                        role=MessageRole.ASSISTANT,
                        content=content
                    ))
                    
                    return SocketResponse(
                        type="chat-response",
                        content=content,
                        success=True,
                        metadata={
                            "start_plan": plan,
                            "activity": asdict(session.current_activity),
                            "triggered_by": "start-intent-with-details"
                        }
                    )
            
            # Flow 2: Greeting & casual chat detection
            if greeting_regex.search(user_message) or casual_chat_regex.search(user_message):
                self.logger.info(f"Detected greeting/casual chat - responding conversationally")
                
                casual_prompt = f"""User sent a greeting or casual message. Respond warmly and conversationally. 
                
                IMPORTANT RULES:
                - Do NOT suggest any activities or include any JSON blocks
                - Just be friendly and welcoming
                - Ask how you can help or what they'd like to explore today
                - Keep response brief and natural
                - Reference their name if available: {session.name or 'there'}
                
                User message: "{user_message}" """
                
                casual_response = await chain.ainvoke({
                    **context_data,
                    "user_message": casual_prompt
                })
                
                session.conversation_history.append(ConversationMessage(
                    role=MessageRole.ASSISTANT,
                    content=casual_response
                ))
                
                return SocketResponse(
                    type="chat-response",
                    content=casual_response,
                    success=True,
                    metadata={
                        "triggered_by": "greeting-or-casual-chat",
                        "weather": asdict(session.current_weather) if session.current_weather else None,
                        "location": asdict(session.location) if session.location else None,
                        "activity_suggested": False
                    }
                )
            
            # Flow 3: Activity decision logic
            decision_prompt = f"""Given the context below and the user's message, answer with a single word: "yes" if suggesting an outdoor activity near the user's location (and suitable for current weather) is appropriate, otherwise "no".
            
            IMPORTANT GUIDELINES:
            - Do NOT suggest activities for simple greetings, casual responses, or general questions
            - Do NOT suggest activities if the user is just chatting or asking about you
            - ONLY suggest activities when the user is explicitly asking for activities, things to do, entertainment, or seems bored
            - Consider if they're asking "what should we do?" or "I'm bored" or similar activity-seeking phrases
            
            Context: {json.dumps(context_data, indent=2)}
            User message: "{user_message}" """
            
            decision_raw = await chain.ainvoke({
                **context_data,
                "user_message": decision_prompt
            })
            
            decision = decision_raw.strip().lower()
            should_suggest = bool(re.search(r'\byes\b', decision))
            
            self.logger.info(f"Activity decision => should_suggest={should_suggest} (raw: {decision_raw.replace(chr(10), ' ')})")
            
            # Flow 4: Generate response based on decision
            if should_suggest:
                # Suggest outdoor activity
                self.logger.info("Suggesting outdoor activity based on context")
                
                city = session.location.city if session.location else "the user"
                lat = session.location.latitude if session.location else None
                lon = session.location.longitude if session.location else None
                weather_desc = session.current_weather.description if session.current_weather else "unknown"
                
                llm_response = await chain.ainvoke({
                    **context_data,
                    "user_message": f"""Suggest exactly one OUTDOOR activity for children near {city}.
                    - Must be realistic for this location (latitude: {lat}, longitude: {lon})
                    - Must be safe and age-appropriate for children
                    - Must consider current weather: {weather_desc}
                    - Return a conversational description AND exactly one fenced JSON activity object with schema:
                    ```json
                    {{
                        "id": "unique-id",
                        "title": "Activity name",
                        "description": "Short overview",
                        "location_type": "outdoor",
                        "suggested_location": "{city}",
                        "materials": [],
                        "instructions": [],
                        "estimated_minutes": 0,
                        "safety_notes": [],
                        "tips": []
                    }}
                    ```
                    
                    User message: "{user_message}" """
                })
            else:
                # Pure conversational response
                self.logger.info("Responding conversationally without activity suggestion")
                
                llm_response = await chain.ainvoke({
                    **context_data,
                    "user_message": f"""Do NOT suggest any activities or include JSON blocks. Respond conversationally and helpfully. 
                    
                    If appropriate:
                    - Offer to help with something specific
                    - Ask clarifying questions
                    - Provide general parenting advice or support
                    - Reference context naturally (weather, location) if relevant
                    
                    User message: "{user_message}" """
                })
            
            self.logger.info(f"LLM Response: {llm_response[:200]}...")
            
            # Flow 5: Parse activity JSON if suggested
            activity = None
            content = llm_response
            
            if should_suggest:
                activity_match = re.search(r'```json\s*(\{[\s\S]*?\})\s*```', llm_response)
                if activity_match:
                    try:
                        activity_data = json.loads(activity_match.group(1))
                        
                        # Validate outdoor activity
                        if activity_data.get('location_type') == 'outdoor':
                            activity = self._validate_and_enhance_activity(activity_data, session)
                            session.current_activity = activity
                            content = re.sub(r'```json\s*\{[\s\S]*?\}\s*```', '', llm_response).strip()
                            self.logger.info(f"Successfully parsed outdoor activity: {activity.title}")
                        else:
                            self.logger.warning("Suggested activity not outdoor — discarding JSON")
                            activity = None
                    except json.JSONDecodeError as e:
                        self.logger.error(f"Error parsing activity JSON: {e}")
                        activity = None
                else:
                    self.logger.info("LLM indicated activity but no JSON found")
            
            # Flow 6: Activity completion handling
            if self._is_activity_completion(user_message) and session.current_activity:
                session.tried_activities.append(session.current_activity)
                self.logger.info(f"Moved completed activity to tried list: {session.current_activity.title}")
                session.current_activity = None
            
            # Flow 7: Save response and return
            session.conversation_history.append(ConversationMessage(
                role=MessageRole.ASSISTANT,
                content=content
            ))
            
            # Keep conversation history manageable
            if len(session.conversation_history) > 20:
                session.conversation_history = session.conversation_history[-20:]
            
            metadata = {
                "triggered_by": "activity-suggestion" if should_suggest else "conversational-response",
                "activity_suggested": bool(activity),
                "decision_made": should_suggest,
                "decision_raw": decision_raw.strip(),
                "weather": asdict(session.current_weather) if session.current_weather else None,
                "location": asdict(session.location) if session.location else None
            }
            
            if activity:
                metadata.update({
                    "activity": asdict(activity),
                    "show_activity_card": True,
                    "context_aware": True
                })
            
            return SocketResponse(
                type="chat-response",
                content=content,
                success=True,
                metadata=metadata
            )
            
        except Exception as error:
            self.logger.error(f"Error in contextual processing: {error}")
            
            fallback_response = f"I understand you're looking for help{f', {session.name}' if session.name else ''}. "
            if session.location:
                fallback_response += f"Here in {session.location.city}, "
            if session.current_weather:
                fallback_response += f"with {session.current_weather.description}, "
            fallback_response += "I'm ready to help with activities, advice, or just chat. What would you like to explore?"
            
            return SocketResponse(
                type="chat-response",
                content=fallback_response,
                success=True,
                metadata={
                    "triggered_by": "error-fallback",
                    "error": str(error)
                }
            )

    def _build_context_data(self, session: UserSession) -> Dict[str, str]:
        """Build context data for LLM prompts"""
        recent_history = '\n'.join([
            f"{msg.role.value}: {msg.content}" 
            for msg in session.conversation_history[-8:]
        ])

        return {
            "user_name": session.name or "there",
            "children_ages": ', '.join(map(str, session.children_ages)) or "not specified",
            "children_preferences": self._format_child_preferences(session.children_preferences),
            "interests": ', '.join(session.interests) or "various activities",
            "current_mood": session.current_mood or "neutral",
            "location": f"{session.location.city}, {session.location.country}" if session.location else "not specified",
            "weather": self._format_weather(session.current_weather),
            "current_activity": f"{session.current_activity.title} - {session.current_activity.description}" if session.current_activity else "none",
            "tried_activities": ', '.join([a.title for a in session.tried_activities]) or "none",
            "saved_activities": ', '.join([a.title for a in session.saved_activities]) or "none",
            "recent_history": recent_history
        }

    def _format_child_preferences(self, preferences: List[ChildPreferences]) -> str:
        """Format child preferences for context"""
        if not preferences:
            return "not specified"

        formatted = []
        for i, pref in enumerate(preferences):
            parts = []
            if pref.energy_level:
                parts.append(f"Energy: {pref.energy_level.value}")
            if pref.attention_span:
                parts.append(f"Attention: {pref.attention_span.value}")
            if pref.social_preference:
                parts.append(f"Social: {pref.social_preference.value}")
            if pref.favorite_activities:
                parts.append(f"Likes: {', '.join(pref.favorite_activities)}")
            if pref.disliked_activities:
                parts.append(f"Dislikes: {', '.join(pref.disliked_activities)}")

            formatted.append(f"Child {i + 1}: {', '.join(parts)}")

        return '; '.join(formatted)

    def _format_weather(self, weather: Optional[WeatherInfo]) -> str:
        """Format weather information for context"""
        if not weather:
            return "not available"
        
        return (f"{weather.temperature}°C, {weather.condition} ({weather.description}), "
                f"{'good for outdoor activities' if weather.is_good_for_outdoor else 'better for indoor activities'}")

    def _validate_and_enhance_activity(self, activity_data: Dict[str, Any], session: UserSession) -> ActivitySuggestion:
        """Validate and enhance activity data"""
        return ActivitySuggestion(
            id=activity_data.get('id', f"activity_{int(datetime.now().timestamp())}_{uuid.uuid4().hex[:9]}"),
            title=activity_data.get('title', 'Fun Activity'),
            description=activity_data.get('description', 'An engaging activity for children'),
            materials=activity_data.get('materials', ['basic supplies']),
            duration=activity_data.get('duration', '30 minutes'),
            age_range=activity_data.get('age_range', f"{', '.join(map(str, session.children_ages))} years" if session.children_ages else 'all ages'),
            difficulty=activity_data.get('difficulty', 'moderate'),
            category=activity_data.get('category', 'creative'),
            activity_type=ActivityType(activity_data.get('activity_type', 'both')),
            location=activity_data.get('location', 'at home'),
            weather_dependent=activity_data.get('weather_dependent', False),
            instructions=activity_data.get('instructions', [
                'Follow the activity description',
                'Be creative and have fun',
                'Take your time',
                'Enjoy the process together'
            ]),
            tips=activity_data.get('tips', [
                'Let children lead the creativity',
                'Take breaks if needed',
                'Take photos to remember the fun'
            ]),
            nearby_venues=activity_data.get('nearby_venues', [])
        )

    def _is_activity_completion(self, message: str) -> bool:
        """Check if message indicates activity completion"""
        completion_phrases = [
            'tried it', 'finished', 'completed', 'done', 'we did it',
            'we tried', 'finished this', 'completed this', 'done with this'
        ]
        
        lower_message = message.lower()
        return any(phrase in lower_message for phrase in completion_phrases)

    async def _handle_store_chat(self, user_id: str, data: Dict[str, Any]) -> SocketResponse:
        """Handle chat storage request"""
        try:
            store_request = StoreChatRequest(**data)
            session = self.user_sessions.get(user_id)
            message_id = store_request.message_id or f"msg_{int(datetime.now().timestamp())}_{uuid.uuid4().hex[:9]}"

            chat_message = {
                "id": message_id,
                "user_id": user_id,
                "sub_user_id": store_request.sub_user_id,
                "content": store_request.content,
                "role": store_request.role.value,
                "timestamp": int(datetime.now().timestamp()),
                "metadata": {
                    "content_length": len(store_request.content),
                    "embedding_dimension": 1536,
                    "embedding_model": "text-embedding-ada-002",
                    "role": store_request.role.value,
                    "session_id": user_id,
                    "stored_at": datetime.now().isoformat(),
                    "user_id": user_id,
                    # Context-aware metadata
                    "mood": session.current_mood if session else "neutral",
                    "location": session.location.city if session and session.location else "",
                    "weather": asdict(session.current_weather) if session and session.current_weather else None,
                    "child_preferences": [asdict(pref) for pref in session.children_preferences] if session else [],
                    **(store_request.metadata or {})
                }
            }

            # Here you would typically store to database
            # await self.chat_service.store_chat_message(chat_message)

            return SocketResponse(
                type="chat-stored",
                content="Message stored with context",
                success=True,
                metadata={"message_id": message_id}
            )
        except Exception as error:
            self.logger.error(f"Error storing chat: {error}")
            return SocketResponse(
                type="error",
                content="Failed to store message",
                success=False,
                error=str(error)
            )

    def _handle_ping(self) -> SocketResponse:
        """Handle ping request"""
        return SocketResponse(
            type="pong",
            content="Context-aware server is alive",
            success=True
        )

    def _handle_reset_session(self, session: UserSession) -> SocketResponse:
        """Handle session reset request"""
        original_id = session.id
        original_created = session.created_at

        # Reset session while preserving ID and creation time
        session.name = None
        session.children_ages = []
        session.children_preferences = []
        session.interests = []
        session.current_mood = None
        session.location = None
        session.current_weather = None
        session.conversation_history = []
        session.current_activity = None
        session.saved_activities = []
        session.tried_activities = []
        session.last_active = datetime.now()

        return SocketResponse(
            type="session-reset",
            content="Session reset successfully! Ready to start fresh with new context.",
            success=True
        )

    def get_health_status(self) -> Dict[str, Any]:
        """Get service health status"""
        return {
            "status": "healthy",
            "timestamp": datetime.now(),
            "active_sessions": len(self.user_sessions),
            "model_connected": self.chat_model is not None,
            "context_aware": True
        }

# ================== FastAPI Application ==================

app = FastAPI(title="AI Parenting Assistant WebSocket API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the gateway
gateway = LLMGateway()

@app.websocket("/wss")
async def websocket_endpoint(websocket: WebSocket):
    client_id = str(uuid.uuid4())
    await gateway.connect(websocket, client_id)
    
    try:
        while True:
            data = await websocket.receive_text()
            await gateway.handle_message(websocket, client_id, data)
    except WebSocketDisconnect:
        gateway.disconnect(client_id)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return gateway.get_health_status()

@app.get("/")
async def root():
    return {"message": "AI Parenting Assistant WebSocket API", "websocket_url": "/wss"}

# ================== Example Usage ==================

if __name__ == "__main__":
    import uvicorn
    
    # Make sure to set your OpenAI API key
    if not os.getenv('OPENAI_API_KEY'):
        print("Warning: OPENAI_API_KEY environment variable not set")
    
    uvicorn.run(
        "main:app",  # Assuming this file is named main.py
        host="0.0.0.0",
        port=3002,
        reload=True,
        log_level="info"
    )