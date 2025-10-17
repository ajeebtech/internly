from openai import OpenAI
import dotenv 
from playwright.async_api import async_playwright
import re
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import csv
from datetime import datetime
from urllib.parse import urlparse
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import asyncio
from composio import Composio
from composio_langchain import LangchainProvider
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain import hub

# Initialize OpenAI client
client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=dotenv.get_key(".env", "OPENROUTER_API_KEY"),
)

@dataclass
class PageAnalysis:
    """Structured data returned by Playwright page analysis"""
    url: str
    title: str
    has_career_content: bool
    has_internship_content: bool
    has_job_content: bool
    form_fields: Dict[str, str]  # field_type -> selector
    contact_emails: List[str]
    popups_detected: List[str]
    page_content_length: int
    navigation_links: List[str]
    is_fruitless: bool

@dataclass
class AgentDecision:
    """Decision made by LangChain agent"""
    action: str  # 'fill_form', 'send_email', 'navigate_to_main', 'skip', 'continue_analysis'
    reasoning: str
    confidence: float
    next_url: Optional[str] = None
    form_data: Optional[Dict[str, str]] = None
    email_data: Optional[Dict[str, str]] = None

class PlaywrightPageAnalyzer:
    """Handles all browser operations and page analysis using Playwright"""
    
    def __init__(self, headless: bool = False):
        self.headless = headless
    
    async def analyze_page(self, url: str) -> PageAnalysis:
        """Analyze a webpage and return structured data"""
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=self.headless)
            page = await browser.new_page()
            
            try:
                # Navigate to page
                await page.goto(url, wait_until="networkidle")
                
                # Handle popups first
                await self._handle_popups(page)
                
                # Extract page data
                title = await page.title()
                page_content = await page.content()
                page_content_lower = page_content.lower()
                
                # Analyze content
                has_career_content = self._has_career_content(page_content_lower)
                has_internship_content = self._has_internship_content(page_content_lower)
                has_job_content = self._has_job_content(page_content_lower)
                
                # Find form fields
                form_fields = await self._find_form_fields(page)
                
                # Find contact emails
                contact_emails = self._find_contact_emails(page_content)
                
                # Detect popups
                popups_detected = await self._detect_popups(page)
                
                # Get navigation links
                navigation_links = await self._get_navigation_links(page)
                
                # Check if page is fruitless
                is_fruitless = self._is_page_fruitless(page_content)
                
                await browser.close()
                
                return PageAnalysis(
                    url=url,
                    title=title,
                    has_career_content=has_career_content,
                    has_internship_content=has_internship_content,
                    has_job_content=has_job_content,
                    form_fields=form_fields,
                    contact_emails=contact_emails,
                    popups_detected=popups_detected,
                    page_content_length=len(page_content),
                    navigation_links=navigation_links,
                    is_fruitless=is_fruitless
                )
                
            except Exception as e:
                await browser.close()
                raise e
    
    async def _handle_popups(self, page) -> bool:
        """Handle cookie popups and other common popups using reliable selectors"""
        await page.wait_for_timeout(2000)  # Wait for popups to load
        
        # Comprehensive cookie popup selectors
        cookie_selectors = [
            'button:has-text("Accept All")',
            'button:has-text("Accept")',
            'button:has-text("I Accept")',
            'button:has-text("Agree")',
            'button:has-text("OK")',
            'button:has-text("Continue")',
            'button:has-text("Allow All")',
            'button:has-text("Allow")',
            'button:has-text("Got it")',
            'button:has-text("Understood")',
            '#onetrust-accept-btn-handler',
            '#cookie-accept',
            '#accept-cookies',
            '.cookie-accept',
            '.consent-accept',
            '.gdpr-accept',
            '[data-testid*="accept"]',
            '[id*="accept"]',
            '[class*="accept"]',
            'button:has-text("×")',
            'button:has-text("✕")',
            '[aria-label="Close"]',
            '[aria-label="Accept"]',
            '.close',
            '.modal-close',
            '.popup-close'
        ]
        
        for selector in cookie_selectors:
            try:
                elements = await page.query_selector_all(selector)
                for element in elements:
                    if await element.is_visible():
                        button_text = (await element.inner_text()).lower()
                        if any(keyword in button_text for keyword in ['accept', 'agree', 'ok', 'continue', 'allow', 'got it', 'understood', '×', '✕']):
                            await element.click()
                            await page.wait_for_timeout(1000)
                            return True
            except:
                continue
        
        # Try escape key as fallback
        try:
            await page.keyboard.press('Escape')
            await page.wait_for_timeout(1000)
        except:
            pass
        
        return False
    
    def _has_career_content(self, content: str) -> bool:
        """Check if page has career-related content"""
        career_keywords = ['career', 'careers', 'jobs', 'employment', 'work', 'hiring', 'opportunities']
        return any(keyword in content for keyword in career_keywords)
    
    def _has_internship_content(self, content: str) -> bool:
        """Check if page has internship-related content"""
        intern_keywords = ['intern', 'internship', 'co-op', 'coop', 'student', 'entry level', 'junior']
        return any(keyword in content for keyword in intern_keywords)
    
    def _has_job_content(self, content: str) -> bool:
        """Check if page has job-related content"""
        job_keywords = ['developer', 'engineer', 'analyst', 'associate', 'coordinator', 'specialist', 'manager']
        return any(keyword in content for keyword in job_keywords)
    
    async def _find_form_fields(self, page) -> Dict[str, str]:
        """Find contact form fields and return field type -> selector mapping with enhanced internship/job form detection"""
        form_fields = {}
        
        # Enhanced field selectors for internship and job applications
        field_selectors = {
            'name': [
                'input[name*="name"]', 'input[id*="name"]', 'input[placeholder*="name"]',
                'input[name*="first"]', 'input[name*="last"]', 'input[id*="first"]', 'input[id*="last"]',
                'input[name*="full_name"]', 'input[name*="applicant_name"]', 'input[name*="candidate_name"]'
            ],
            'email': [
                'input[type="email"]', 'input[name*="email"]', 'input[id*="email"]',
                'input[placeholder*="email"]', 'input[name*="applicant_email"]', 'input[name*="candidate_email"]'
            ],
            'phone': [
                'input[type="tel"]', 'input[name*="phone"]', 'input[id*="phone"]',
                'input[placeholder*="phone"]', 'input[name*="mobile"]', 'input[name*="telephone"]',
                'input[name*="contact_number"]', 'input[name*="phone_number"]'
            ],
            'company': [
                'input[name*="company"]', 'input[id*="company"]', 'input[placeholder*="company"]',
                'input[name*="organization"]', 'input[name*="employer"]', 'input[name*="current_company"]'
            ],
            'position': [
                'input[name*="position"]', 'input[id*="position"]', 'input[placeholder*="position"]',
                'input[name*="title"]', 'input[name*="job"]', 'input[name*="role"]',
                'input[name*="desired_position"]', 'input[name*="applying_for"]', 'input[name*="job_title"]',
                'select[name*="position"]', 'select[name*="role"]', 'select[name*="job"]'
            ],
            'location': [
                'input[name*="location"]', 'input[id*="location"]', 'input[placeholder*="location"]',
                'input[name*="city"]', 'input[name*="address"]', 'input[name*="residence"]',
                'input[name*="current_location"]', 'input[name*="preferred_location"]'
            ],
            'message': [
                'textarea[name*="message"]', 'textarea[id*="message"]', 'textarea[placeholder*="message"]',
                'textarea[name*="comment"]', 'textarea[name*="inquiry"]', 'textarea[name*="question"]',
                'textarea[name*="cover_letter"]', 'textarea[name*="motivation"]', 'textarea[name*="why_interested"]',
                'textarea[name*="additional_info"]', 'textarea[name*="experience"]'
            ],
            'resume': [
                'input[type="file"][name*="resume"]', 'input[type="file"][name*="cv"]',
                'input[type="file"][name*="document"]', 'input[type="file"][name*="attachment"]'
            ],
            'experience': [
                'input[name*="experience"]', 'input[name*="years_experience"]', 'input[name*="work_experience"]',
                'select[name*="experience"]', 'select[name*="years"]'
            ],
            'education': [
                'input[name*="education"]', 'input[name*="degree"]', 'input[name*="university"]',
                'input[name*="college"]', 'input[name*="school"]', 'select[name*="education"]'
            ],
            'availability': [
                'input[name*="availability"]', 'input[name*="start_date"]', 'input[name*="when_available"]',
                'select[name*="availability"]', 'input[name*="immediate"]'
            ]
        }
        
        # Check for form types (internship vs job application)
        form_type_indicators = {
            'internship': [
                'input[name*="intern"]', 'input[id*="intern"]', 'input[placeholder*="intern"]',
                'select[name*="intern"]', 'textarea[name*="intern"]',
                'input[name*="internship"]', 'input[id*="internship"]'
            ],
            'job_application': [
                'input[name*="job"]', 'input[id*="job"]', 'input[placeholder*="job"]',
                'select[name*="job"]', 'textarea[name*="job"]',
                'input[name*="position"]', 'input[name*="role"]'
            ]
        }
        
        # Detect form type
        form_type = 'general'
        for indicator_type, selectors in form_type_indicators.items():
            for selector in selectors:
                try:
                    element = await page.query_selector(selector)
                    if element and await element.is_visible():
                        form_type = indicator_type
                        form_fields['form_type'] = indicator_type
                        break
                except:
                    continue
            if form_type != 'general':
                break
        
        # Find form fields
        for field_type, selectors in field_selectors.items():
            for selector in selectors:
                try:
                    element = await page.query_selector(selector)
                    if element and await element.is_visible():
                        form_fields[field_type] = selector
                        break
                except:
                    continue
        
        # Add form type to the fields
        if 'form_type' not in form_fields:
            form_fields['form_type'] = form_type
        
        return form_fields
    
    def _find_contact_emails(self, page_content: str) -> List[str]:
        """Extract contact emails from page content"""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, page_content)
        
        # Remove duplicates and filter out common non-career emails
        unique_emails = list(set(emails))
        filtered_emails = []
        
        exclude_patterns = [
            'noreply', 'no-reply', 'donotreply', 'do-not-reply',
            'support', 'help', 'info', 'admin', 'webmaster',
            'example', 'test', 'demo', 'sample'
        ]
        
        for email in unique_emails:
            email_lower = email.lower()
            if not any(pattern in email_lower for pattern in exclude_patterns):
                filtered_emails.append(email)
        
        return filtered_emails
    
    async def _detect_popups(self, page) -> List[str]:
        """Detect any remaining popups on the page"""
        popup_selectors = [
            '[class*="popup"]', '[class*="modal"]', '[class*="overlay"]',
            '[class*="banner"]', '[class*="notice"]', '[id*="popup"]',
            '[id*="modal"]', '[id*="cookie"]', '[id*="consent"]'
        ]
        
        detected_popups = []
        for selector in popup_selectors:
            try:
                elements = await page.query_selector_all(selector)
                for element in elements:
                    if await element.is_visible():
                        detected_popups.append(selector)
            except:
                continue
        
        return detected_popups
    
    async def _get_navigation_links(self, page) -> List[str]:
        """Get navigation links from the page"""
        try:
            links = await page.query_selector_all('a[href]')
            navigation_links = []
            for link in links:
                href = await link.get_attribute('href')
                if href and href.startswith('http'):
                    navigation_links.append(href)
            return navigation_links[:10]  # Limit to first 10 links
        except:
            return []
    
    def _is_page_fruitless(self, page_content: str) -> bool:
        """Determine if a page is fruitless (no useful content)"""
        fruitless_indicators = [
            'no openings', 'no positions', 'no jobs', 'no opportunities',
            'currently not hiring', 'not hiring', 'no vacancies',
            'check back later', 'coming soon', 'under construction',
            'page not found', '404', 'error', 'maintenance'
        ]
        
        page_content_lower = page_content.lower()
        
        if any(indicator in page_content_lower for indicator in fruitless_indicators):
            return True
        
        if len(page_content.strip()) < 500:
            return True
        
        empty_patterns = [
            'we are always looking for talented individuals',
            'send us your resume',
            'no current openings',
            'join our talent pool'
        ]
        
        return any(pattern in page_content_lower for pattern in empty_patterns)
    
    def fill_form(self, url: str, form_fields: Dict[str, str], personal_info: Dict[str, str]) -> bool:
        """Fill a contact form with personal information, enhanced for internship/job applications"""
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=False)
            page = browser.new_page()
            
            try:
                page.goto(url, wait_until="networkidle")
                self._handle_popups(page)
                
                form_type = form_fields.get('form_type', 'general')
                print(f"📝 Filling {form_type} form...")
                
                filled_fields = 0
                skipped_fields = 0
                
                # Enhanced field mapping for different form types
                field_mapping = {
                    'name': personal_info.get('name', ''),
                    'email': personal_info.get('email', ''),
                    'phone': personal_info.get('phone', ''),
                    'company': personal_info.get('company', ''),
                    'position': personal_info.get('position', ''),
                    'location': personal_info.get('location', ''),
                    'message': personal_info.get('message', ''),
                    'experience': personal_info.get('experience', ''),
                    'education': personal_info.get('education', ''),
                    'availability': personal_info.get('availability', 'Immediate')
                }
                
                # Special handling for internship forms
                if form_type == 'internship':
                    field_mapping['position'] = 'Intern'
                    field_mapping['message'] = personal_info.get('internship_message', 
                        f"I am interested in internship opportunities at your company. I am a passionate student/professional looking to gain valuable experience in your industry.")
                
                # Special handling for job application forms
                elif form_type == 'job_application':
                    field_mapping['message'] = personal_info.get('job_message', 
                        f"I am interested in career opportunities at your company. I believe my skills and experience would be a valuable addition to your team.")
                
                for field_type, selector in form_fields.items():
                    if field_type == 'form_type':
                        continue
                        
                    if field_type in field_mapping and field_mapping[field_type]:
                        try:
                            element = page.query_selector(selector)
                            if element and element.is_visible():
                                # Handle different input types
                                if element.tag_name.lower() == 'select':
                                    # For select elements, try to select by value or text
                                    try:
                                        element.select_option(value=field_mapping[field_type])
                                    except:
                                        element.select_option(label=field_mapping[field_type])
                                else:
                                    element.fill(field_mapping[field_type])
                                
                                filled_fields += 1
                                print(f"✅ Filled {field_type}: {field_mapping[field_type]}")
                            else:
                                print(f"⚠️ Field {field_type} not visible or found")
                                skipped_fields += 1
                        except Exception as e:
                            print(f"❌ Failed to fill {field_type}: {e}")
                            skipped_fields += 1
                    else:
                        print(f"⚠️ No data available for {field_type}")
                        skipped_fields += 1
                
                print(f"\n📊 Form Filling Summary:")
                print(f"✅ Successfully filled: {filled_fields} fields")
                print(f"⚠️ Skipped: {skipped_fields} fields")
                print(f"📝 Form type: {form_type}")
                
                if filled_fields > 0:
                    print(f"\n🎉 Form filling completed successfully!")
                    print(f"📝 Please review the form and submit manually if needed.")
                else:
                    print(f"\n❌ No fields were filled successfully.")
                
                # Keep browser open for manual review
                input("\nPress Enter to close the browser...")
                browser.close()
                return filled_fields > 0
                
            except Exception as e:
                browser.close()
                print(f"❌ Error filling form: {e}")
                return False

class ComposioEmailService:
    """Simplified Composio email service that works"""
    
    def __init__(self, api_key: str, user_id: str):
        self.api_key = api_key
        self.user_id = user_id
        self.composio = Composio(api_key=api_key, provider=LangchainProvider())
        self.tools = self.composio.tools.get(user_id=user_id, tools=['GMAIL_SEND_EMAIL'])
        
        # Create agent
        openai_client = ChatOpenAI(
            model='openai/gpt-4o-mini',
            base_url='https://openrouter.ai/api/v1',
            api_key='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'
        )
        
        self.agent = create_openai_tools_agent(openai_client, self.tools, hub.pull('hwchase17/openai-tools-agent'))
        self.agent_executor = AgentExecutor(agent=self.agent, tools=self.tools, verbose=False)
        
        print("✅ Composio email service initialized successfully")
    
    def send_email(self, to_email: str, subject: str, body: str) -> bool:
        """Send an email using Composio"""
        try:
            task = f'Send an email to {to_email} with the subject "{subject}" and the body "{body}"'
            result = self.agent_executor.invoke({'input': task})
            return True
        except Exception as e:
            print(f"❌ Failed to send email: {e}")
            return False
    
    def send_career_inquiry_email(self, to_email: str, company_name: str, personal_info: Dict[str, str]) -> bool:
        """Send a career inquiry email"""
        subject = f"Career Opportunity Inquiry - {personal_info.get('name', 'Professional')}"
        
        body = f"""Dear Hiring Manager,

I hope this email finds you well. I am writing to express my interest in career opportunities at {company_name}.

I am a passionate professional with experience in software development and automation. I am particularly interested in roles that allow me to contribute to innovative projects and work with cutting-edge technologies.

I would welcome the opportunity to discuss how my skills and experience can contribute to your team. Please let me know if there are any current openings that might be a good fit.

Thank you for your time and consideration.

Best regards,
{personal_info.get('name', 'Professional')}
Email: {personal_info.get('email', 'N/A')}
Phone: {personal_info.get('phone', 'N/A')}"""
        
        return self.send_email(to_email, subject, body)


class LangChainAgent:
    """Handles high-level reasoning and decision making using LangChain/OpenAI with Composio email integration"""
    
    def __init__(self, enable_composio_email: bool = True):
        self.client = client
        self.composio_email_service = None
        self.composio_email_enabled = enable_composio_email
        
        if enable_composio_email:
            self._initialize_composio_email()
    
    def _initialize_composio_email(self):
        """Initialize Composio email service"""
        try:
            api_key = dotenv.get_key(".env", "COMPOSIO_API_KEY")
            user_id = dotenv.get_key(".env", "COMPOSIO_USER_ID")
            
            if api_key and user_id:
                self.composio_email_service = ComposioEmailService(api_key, user_id)
                print("📧 Composio email service initialized successfully")
            else:
                print("⚠️ Missing COMPOSIO_API_KEY or COMPOSIO_USER_ID in .env file")
                self.composio_email_enabled = False
        except Exception as e:
            print(f"⚠️ Composio email service initialization failed: {e}")
            self.composio_email_enabled = False
    
    async def analyze_and_decide(self, page_analysis: PageAnalysis) -> AgentDecision:
        """Analyze page data and make intelligent decisions about forms vs emails"""
        
        # Create structured prompt for the agent
        analysis_summary = self._create_analysis_summary(page_analysis)
        
        # Enhanced system prompt with intelligent decision-making
        system_prompt = """You are an advanced career opportunity analysis agent with intelligent decision-making capabilities. Based on structured page analysis data, decide what action to take next using this priority system:

DECISION PRIORITY (in order):
1. 'fill_form': If application forms are available (especially for internships) - FILL THE FORM
2. 'send_email': If ONLY email addresses are found (no forms) - SEND EMAIL
3. 'skip': If neither forms nor emails are available - SKIP THIS PAGE

SPECIFIC RULES:
- If internship openings are found AND forms are available → 'fill_form' (HIGHEST PRIORITY)
- If job openings are found AND forms are available → 'fill_form' 
- If forms are available (any type) → 'fill_form' (PREFER FORMS OVER EMAILS)
- If ONLY email addresses are found (no forms) → 'send_email'
- If neither forms nor emails → 'skip'
- If page is fruitless → 'navigate_to_main'

Available actions:
- 'fill_form': Fill application/contact forms (PREFERRED when available)
- 'send_email': Send email ONLY when no forms are available
- 'navigate_to_main': Navigate to main page if current page is fruitless
- 'skip': Skip this page (no forms or emails available)
- 'continue_analysis': Continue analyzing current page

Respond with a JSON object:
{
    "action": "action_name",
    "reasoning": "explanation of decision",
    "confidence": 0.0-1.0,
    "next_url": "url_if_navigating",
    "form_data": {"field": "value"} if filling form,
    "email_data": {"to": "email", "subject": "subject", "body": "body"} if sending email
}"""
        
        completion = self.client.chat.completions.create(
            model="openai/gpt-oss-20b:free",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": f"Analyze this page data and decide next action:\n\n{analysis_summary}"
                }
            ]
        )
        
        try:
            response = completion.choices[0].message.content
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                decision_data = json.loads(response[json_start:json_end])
                return AgentDecision(
                    action=decision_data.get("action", "skip"),
                    reasoning=decision_data.get("reasoning", "No reasoning provided"),
                    confidence=decision_data.get("confidence", 0.5),
                    next_url=decision_data.get("next_url"),
                    form_data=decision_data.get("form_data"),
                    email_data=decision_data.get("email_data")
                )
            else:
                return AgentDecision(
                    action="skip",
                    reasoning="Failed to parse AI response",
                    confidence=0.0
                )
        except Exception as e:
            print(f"Error parsing AI response: {e}")
            return AgentDecision(
                action="skip",
                reasoning=f"Error in AI analysis: {e}",
                confidence=0.0
            )
    
    async def execute_action(self, decision: AgentDecision, page_analysis: PageAnalysis, personal_info: Dict[str, str]) -> Dict[str, Any]:
        """Execute actions using Composio email service"""
        
        result = {
            'action': decision.action,
            'status': 'pending',
            'composio_email_used': False,
            'details': {}
        }
        
        # Execute email action using Composio
        if decision.action == "send_email" and self.composio_email_enabled and self.composio_email_service:
            print("📧 Sending email using Composio email service...")
            try:
                # Extract company name from URL
                company_name = page_analysis.url.split('//')[-1].split('/')[0].replace('www.', '').title()
                
                success = self.composio_email_service.send_career_inquiry_email(
                    decision.email_data.get("to", "") if decision.email_data else page_analysis.contact_emails[0] if page_analysis.contact_emails else "",
                    company_name,
                    personal_info
                )
                
                if success:
                    result['status'] = 'email_sent'
                    result['composio_email_used'] = True
                    result['contact_method'] = 'composio_email'
                    print("✅ Email sent successfully via Composio!")
                else:
                    print("❌ Failed to send email via Composio")
                    result['status'] = 'email_failed'
                    
            except Exception as e:
                print(f"❌ Error sending email via Composio: {e}")
                result['status'] = 'error'
                result['error'] = str(e)
        
        # Execute form filling action
        elif decision.action == "fill_form":
            print("📝 Form filling action detected - manual form filling required")
            result['status'] = 'form_filling_required'
            result['form_fields'] = decision.form_data
            result['details'] = decision.form_data
        
        # Execute skip action
        elif decision.action == "skip":
            print("⏭️ Skipping page - no forms or emails available")
            result['status'] = 'skipped'
            result['reason'] = decision.reasoning
        
        # Execute navigation action
        elif decision.action == "navigate_to_main":
            print("🔄 Navigating to main page - current page is fruitless")
            result['status'] = 'navigation_required'
            result['next_url'] = decision.next_url
        
        return result
    
    def _create_analysis_summary(self, analysis: PageAnalysis) -> str:
        """Create a structured summary of page analysis for the agent with enhanced form/email decision logic"""
        
        # Analyze form availability and type
        form_analysis = ""
        if analysis.form_fields:
            form_type = analysis.form_fields.get('form_type', 'general')
            form_fields = [k for k in analysis.form_fields.keys() if k != 'form_type']
            
            form_analysis = f"""
FORM ANALYSIS:
- Form Type: {form_type}
- Available Fields: {form_fields}
- Form Available: YES
- Recommendation: FILL FORM (PREFERRED ACTION)"""
        else:
            form_analysis = """
FORM ANALYSIS:
- Form Available: NO
- Recommendation: CHECK FOR EMAILS"""
        
        # Analyze email availability
        email_analysis = ""
        if analysis.contact_emails:
            email_analysis = f"""
EMAIL ANALYSIS:
- Emails Found: {analysis.contact_emails}
- Email Available: YES
- Recommendation: {'SEND EMAIL (if no forms)' if analysis.form_fields else 'SEND EMAIL (ONLY OPTION)'}"""
        else:
            email_analysis = """
EMAIL ANALYSIS:
- Email Available: NO
- Recommendation: SKIP PAGE"""
        
        # Overall recommendation
        if analysis.form_fields:
            recommendation = "FILL FORM (HIGHEST PRIORITY - Forms are available)"
        elif analysis.contact_emails:
            recommendation = "SEND EMAIL (Only option - No forms available)"
        else:
            recommendation = "SKIP PAGE (No forms or emails available)"
        
        return f"""
Page Analysis Summary:
- URL: {analysis.url}
- Title: {analysis.title}
- Has Career Content: {analysis.has_career_content}
- Has Internship Content: {analysis.has_internship_content}
- Has Job Content: {analysis.has_job_content}
- Is Fruitless: {analysis.is_fruitless}

{form_analysis}

{email_analysis}

OVERALL RECOMMENDATION: {recommendation}

Additional Info:
- Popups Detected: {analysis.popups_detected}
- Page Content Length: {analysis.page_content_length}
- Navigation Links: {len(analysis.navigation_links)} links found
"""

def load_personal_info() -> Dict[str, str]:
    """Load personal information from personalinfo.txt"""
    try:
        with open('personalinfo.txt', 'r') as f:
            content = f.read()
        
        personal_info = {}
        for line in content.strip().split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                personal_info[key.strip().lower()] = value.strip()
        
        return personal_info
    except FileNotFoundError:
        print("❌ personalinfo.txt not found. Please create it with your information.")
        return {}

def get_main_page_url(url: str) -> str:
    """Extract the main page URL from any given URL"""
    parsed = urlparse(url)
    main_url = f"{parsed.scheme}://{parsed.netloc}"
    return main_url

def send_career_email(to_email: str, company_url: str, personal_info: Dict[str, str]) -> bool:
    """Send a career inquiry email"""
    
    smtp_server = "smtp.gmail.com"
    smtp_port = 587
    sender_email = personal_info.get('email', 'your-email@gmail.com')
    sender_password = input(f"Enter password for {sender_email}: ")
    
    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = to_email
    msg['Subject'] = f"Career Opportunity Inquiry - {personal_info.get('name', 'Your Name')}"
    
    body = f"""
Dear Hiring Team,

I hope this email finds you well. I am writing to express my interest in career opportunities at your company.

About me:
- Name: {personal_info.get('name', 'N/A')}
- Position: {personal_info.get('position', 'N/A')}
- Company: {personal_info.get('company', 'N/A')}
- Location: {personal_info.get('location', 'N/A')}
- Experience: {personal_info.get('experience', 'N/A')}
- Skills: {personal_info.get('skills', 'N/A')}

{personal_info.get('message', 'I am very interested in learning about opportunities at your company and would love to discuss how my skills and experience can contribute to your team.')}

I would appreciate the opportunity to discuss potential roles and learn more about your company culture and values.

Thank you for your time and consideration. I look forward to hearing from you.

Best regards,
{personal_info.get('name', 'Your Name')}

---
Portfolio: {personal_info.get('portfolio', 'N/A')}
LinkedIn: {personal_info.get('linkedin', 'N/A')}
Phone: {personal_info.get('phone', 'N/A')}
    """
    
    msg.attach(MIMEText(body, 'plain'))
    
    try:
        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(sender_email, sender_password)
        text = msg.as_string()
        server.sendmail(sender_email, to_email, text)
        server.quit()
        
        print(f"✅ Email sent successfully to: {to_email}")
        return True
        
    except Exception as e:
        print(f"❌ Error sending email to {to_email}: {e}")
        return False

def get_db_connection():
    """Get database connection using the same settings as test_db_connection.py"""
    import pymssql
    
    server = '127.0.0.1'
    port = 1433
    database = 'master'
    username = 'sa'
    password = 'MyStrongP@ssw0rd'
    
    return pymssql.connect(
        server=server,
        port=port,
        database=database,
        user=username,
        password=password
    )

def get_urls_from_database():
    """Get URLs from apply_cleaned table that haven't been processed yet"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        query = """
        SELECT id, url, company_name 
        FROM dbo.apply_cleaned 
        WHERE (status_ IS NULL OR status_ = '') 
        AND url IS NOT NULL 
        ORDER BY id
        """
        
        cursor.execute(query)
        results = cursor.fetchall()
        
        conn.close()
        
        print(f"📋 Found {len(results)} URLs to process")
        return results
        
    except Exception as e:
        print(f"❌ Error getting URLs from database: {e}")
        return []

def update_url_status(url_id, status, apply_way=None, ticker=None):
    """Update the status and apply_way for a specific URL in the database"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        update_sql = """
        UPDATE dbo.apply_cleaned 
        SET status_ = %s, apply_way = %s, ticker = %s
        WHERE id = %s
        """
        
        cursor.execute(update_sql, (status, apply_way, ticker, url_id))
        conn.commit()
        conn.close()
        
        print(f"💾 Updated URL ID {url_id}: status='{status}', apply_way='{apply_way}', ticker='{ticker}'")
        
    except Exception as e:
        print(f"❌ Error updating URL status: {e}")

async def analyze_career_page_smart(url: str) -> Dict:
    """Main function that orchestrates Playwright analysis and enhanced LangChain decision making with Tool Router"""
    
    print(f"🎯 Enhanced Smart Analysis Starting: {url}")
    
    # Initialize components
    analyzer = PlaywrightPageAnalyzer(headless=False)
    agent = LangChainAgent(enable_composio_email=True)
    personal_info = load_personal_info()
    
    result = {
        'url': url,
        'status': 'error',
        'contact_method': None,
        'main_page_checked': False,
        'tool_router_used': False,
        'composio_email_used': False,
        'enhanced_actions': []
    }
    
    try:
        # Step 1: Analyze the page with Playwright
        print("🔍 Step 1: Analyzing page with Playwright...")
        page_analysis = await analyzer.analyze_page(url)
        
        # Step 2: Get decision from enhanced LangChain agent
        print("🧠 Step 2: Getting decision from enhanced LangChain agent...")
        decision = await agent.analyze_and_decide(page_analysis)
        
        print(f"🎯 Agent Decision: {decision.action}")
        print(f"💭 Reasoning: {decision.reasoning}")
        print(f"📊 Confidence: {decision.confidence}")
        
        # Step 3: Execute the decision with enhanced capabilities
        print("⚡ Step 3: Executing enhanced agent decision...")
        
        # Try enhanced actions first if Composio email is available
        if agent.composio_email_enabled and agent.composio_email_service:
            enhanced_result = await agent.execute_action(decision, page_analysis, personal_info)
            result['enhanced_actions'].append(enhanced_result)
            
            if enhanced_result.get('composio_email_used', False):
                result['composio_email_used'] = enhanced_result.get('composio_email_used', False)
                result['status'] = enhanced_result['status']
                result['contact_method'] = enhanced_result.get('contact_method', decision.action)
                print(f"✅ Enhanced action completed: {enhanced_result['status']}")
        
        # Fallback to traditional actions if enhanced actions didn't work or aren't available
        if not result['composio_email_used']:
            print("🔄 Falling back to traditional actions...")
            
            if decision.action == "navigate_to_main" and decision.next_url:
                print(f"🔄 Navigating to main page: {decision.next_url}")
                main_page_analysis = await analyzer.analyze_page(decision.next_url)
                main_page_decision = await agent.analyze_and_decide(main_page_analysis)
                
                result['main_page_checked'] = True
                result['url'] = decision.next_url
                
                # Execute main page decision
                if main_page_decision.action == "fill_form" and personal_info:
                    success = analyzer.fill_form(decision.next_url, main_page_analysis.form_fields, personal_info)
                    if success:
                        result['status'] = 'form_filled'
                        result['contact_method'] = 'form'
                
                elif main_page_decision.action == "send_email" and main_page_analysis.contact_emails:
                    for email in main_page_analysis.contact_emails:
                        if send_career_email(email, decision.next_url, personal_info):
                            result['status'] = 'email_sent'
                            result['contact_method'] = 'email'
                            break
            
            elif decision.action == "fill_form" and personal_info:
                print("📝 Filling contact form...")
                success = analyzer.fill_form(url, page_analysis.form_fields, personal_info)
                if success:
                    result['status'] = 'form_filled'
                    result['contact_method'] = 'form'
            
            elif decision.action == "send_email" and page_analysis.contact_emails:
                print("📧 Sending career emails...")
                for email in page_analysis.contact_emails:
                    if send_career_email(email, url, personal_info):
                        result['status'] = 'email_sent'
                        result['contact_method'] = 'email'
                        break
            
            elif decision.action == "skip":
                result['status'] = 'skipped_no_opportunities'
            
            elif decision.action == "continue_analysis":
                if page_analysis.has_internship_content:
                    result['status'] = 'internship_opportunity'
                elif page_analysis.has_job_content:
                    result['status'] = 'other_roles_available'
                else:
                    result['status'] = 'career_page_no_contacts'
        
        # Print summary
        print_career_analysis_summary(result)
        
        return result
        
    except Exception as e:
        print(f"❌ Error in enhanced smart analysis: {e}")
        result['status'] = 'error'
        return result

def print_career_analysis_summary(result):
    """Print a formatted summary of the career analysis"""
    print("\n" + "="*60)
    print("📊 ENHANCED CAREER ANALYSIS SUMMARY")
    print("="*60)
    print(f"🌐 URL: {result['url']}")
    print(f"🏠 Main Page Checked: {'✅' if result.get('main_page_checked', False) else '❌'}")
    print(f"📞 Contact Method: {result['contact_method'] or 'None'}")
    print(f"📋 Status: {result['status']}")
    print(f"🔧 Tool Router Used: {'✅' if result.get('tool_router_used', False) else '❌'}")
    print(f"📧 Composio Email Used: {'✅' if result.get('composio_email_used', False) else '❌'}")
    
    if result.get('enhanced_actions'):
        print(f"⚡ Enhanced Actions: {len(result['enhanced_actions'])}")
        for i, action in enumerate(result['enhanced_actions'], 1):
            print(f"   {i}. {action['action']}: {action['status']}")
            if action.get('composio_email_used'):
                print(f"      📧 Sent via Composio")
            elif action.get('tool_router_used'):
                print(f"      🔧 Sent via Tool Router")
    
    print("="*60)

async def process_all_urls():
    """Process all URLs from the database using the enhanced smart architecture with Tool Router"""
    urls = get_urls_from_database()
    
    if not urls:
        print("❌ No URLs found to process")
        return
    
    print(f"🚀 Starting enhanced smart processing of {len(urls)} URLs with Tool Router...")
    
    for i, (url_id, url, company_name) in enumerate(urls, 1):
        print(f"\n{'='*60}")
        print(f"📊 Processing {i}/{len(urls)}: {company_name or 'Unknown Company'}")
        print(f"🌐 URL: {url}")
        print(f"🆔 ID: {url_id}")
        print(f"{'='*60}")
        
        # Update ticker to show current progress
        update_url_status(url_id, "processing", None, f"processing_{i}_{len(urls)}")
        
        try:
            # Analyze using the enhanced smart architecture
            result = await analyze_career_page_smart(url)
            
            if result:
                # Update with results
                status = result['status']
                apply_way = result['contact_method']
                ticker = f"completed_{i}_{len(urls)}"
                
                # Add Tool Router status to ticker if used
                if result.get('tool_router_used'):
                    ticker += "_enhanced"
                
                update_url_status(url_id, status, apply_way, ticker)
                
                tool_router_status = "🔧" if result.get('tool_router_used') else "📝"
                print(f"✅ Completed: {company_name} - Status: {status}, Method: {apply_way} {tool_router_status}")
            else:
                update_url_status(url_id, "error", None, f"error_{i}_{len(urls)}")
                print(f"❌ Failed to analyze: {company_name}")
                
        except Exception as e:
            print(f"❌ Error processing {url}: {e}")
            update_url_status(url_id, "error", None, f"error_{i}_{len(urls)}")
        
        # Small delay between requests
        import time
        time.sleep(2)
    
    print(f"\n🎉 Finished enhanced smart processing of all {len(urls)} URLs!")

async def test_smart_architecture():
    """Test the enhanced smart architecture with Tool Router using a sample URL"""
    test_url = "https://example.com/careers"
    
    print("🧪 Testing Enhanced Smart Architecture with Tool Router...")
    print(f"🌐 Test URL: {test_url}")
    
    try:
        result = await analyze_career_page_smart(test_url)
        print(f"✅ Test completed with status: {result['status']}")
        print(f"🔧 Tool Router used: {result.get('tool_router_used', False)}")
    except Exception as e:
        print(f"❌ Test failed: {e}")

# Test functions - uncomment to use:

# Test enhanced smart architecture with Tool Router
# asyncio.run(test_smart_architecture())

# Process all URLs from database using enhanced smart architecture with Tool Router
asyncio.run(process_all_urls())

# Example usage for single URL analysis
# asyncio.run(analyze_career_page_smart("https://example.com/careers"))