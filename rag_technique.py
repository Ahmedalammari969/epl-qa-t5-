
import os
import pandas as pd
import re
from typing import List, Dict, Any, Optional
from tqdm import tqdm

try:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    from datasets import Dataset

    #وكيل البحث
    from tavily import TavilyClient
    TAVILY_CLIENT = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY", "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"))

except ImportError:
    print("يرجى تثبيت المكتبات المطلوبة: pip install transformers peft torch datasets tqdm pandas tavily-python bitsandbytes acceler")

# ----------------------------------------------------------------------
# 1. دالة دمج ملفات CSV (Data Preprocessing)
# ----------------------------------------------------------------------

def load_data(file_path: str) -> Optional[pd.DataFrame]:

    try:
        df = pd.read_csv(file_path)

        df.columns = df.columns.str.strip()
        df = df.fillna(0)
        return df
    except FileNotFoundError:
        print(f"خطأ: الملف غير موجود في المسار: {file_path}")
        return None
    except Exception as e:
        print(f"خطأ في قراءة الملف {file_path}: {e}")
        return None

def merge_agent_data(paths: List[str], merge_on_column: str) -> Optional[pd.DataFrame]:
    all_files = []
    for path in paths:
        if os.path.isdir(path):
            # إذا كان المسار مجلداً، ابحث عن جميع ملفات CSV داخله
            for root, _, files in os.walk(path):
                for file in files:
                    if file.endswith('.csv'):
                        all_files.append(os.path.join(root, file))
        elif os.path.isfile(path) and path.endswith('.csv'):

            all_files.append(path)

    if not all_files:
        print("تحذير: لم يتم العثور على أي ملفات CSV في المسارات المحددة.")
        return None

    all_data = []
    for path in all_files:
        df = load_data(path)
        if df is not None:
            all_data.append(df)

    if not all_data:
        print("تحذير: لم يتم تحميل أي بيانات لدمجها.")
        return None

    # دمج جميع إطارات البيانات
    merged_df = pd.concat(all_data, ignore_index=True)

    # إزالة التكرارات بناءً على جميع الأعمدة
    merged_df.drop_duplicates(keep='first', inplace=True)
    print(f"تم دمج {len(all_files)} ملفات بنجاح وإزالة التكرارات    . الحجم النهائي: {len(merged_df)} صف.")

    return merged_df

# ----------------------------------------------------------------------
# 2. وكلاء البيانات المتخصصون (Specialized Data Agents)
# ----------------------------------------------------------------------

class PlayerAgent:
    """وكيل متخصص في استخراج بيانات اللاعبين الفردية."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe
        # تحسين الأداء: تعيين عمود 'Player' كفهرس (Index) للبحث السريع
        if self.df is not None and 'Player' in self.df.columns:
            self.df.set_index('Player', inplace=True)
        print("تم تهيئة وكيل بيانات اللاعبين بنجاح.")

    def search(self, player_name: str, metric_name: str) -> Optional[Any]:
        """
        يبحث عن قيمة مقياس معين للاعب محدد.
        :param player_name: اسم اللاعب (مثل 'Harry Kane').
        :param metric_name: اسم المقياس/العمود (مثل 'Goals').
        :return: القيمة الرقمية أو None.
        """
        if self.df is None or metric_name not in self.df.columns:
            return None

        try:
            # استخدام .loc للبحث السريع في الفهرس
            if player_name in self.df.index:
                return self.df.loc[player_name, metric_name]


            return None
        except Exception as e:
            print(f"خطأ أثناء البحث في بيانات اللاعبين: {e}")
            return None

class MatchAgent:
    """وكيل متخصص في استخراج بيانات المباريات الأساسية."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe
        #   إنشاء عمود مفتاحي مركب للبحث السريع
        if self.df is not None and 'Home' in self.df.columns and 'Away' in self.df.columns:
            self.df['MatchKey'] = self.df['Home'].astype(str) + ' vs ' + self.df['Away'].astype(str)
            self.df.set_index('MatchKey', inplace=True)
        print("تم تهيئة وكيل بيانات المباريات بنجاح.")

    def search(self, team_home: str, team_away: str, metric_name: str) -> Optional[Any]:
        """
        يبحث عن قيمة مقياس معين لمباراة محددة.
        :param team_home: اسم الفريق المضيف.
        :param team_away: اسم الفريق الضيف.
        :param metric_name: اسم المقياس/العمود (مثل 'Home_Goals').
        :return: القيمة الرقمية أو None.
        """
        if self.df is None or metric_name not in self.df.columns:
            return None

        try:
            search_key = f"{team_home} vs {team_away}"

            # استخدام .loc للبحث السريع في الفهرس المركب
            if search_key in self.df.index:
                return self.df.loc[search_key, metric_name]


            return None
        except Exception as e:
            print(f"خطأ أثناء البحث في بيانات المباريات: {e}")
            return None

class MatchStatsAgent:
    """وكيل متخصص في استخراج بيانات إحصائيات المباريات التفصيلية (مثل xG)."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe
        # تحسين الأداء: التأكد من وجود عمود 'Player' و 'xG_Value' قبل الفهرسة
        if self.df is not None and len(self.df.columns) >= 7:
            # إعادة تسمية الأعمدة لسهولة الوصول (بناءً على المعاينة)
            self.df.rename(columns={self.df.columns[4]: 'Player', self.df.columns[6]: 'xG_Value'}, inplace=True)

        # تحويل عمود اللاعبين إلى فئة (Category) لتحسين الذاكرة والسرعة
        if self.df is not None and 'Player' in self.df.columns:
            self.df['Player'] = self.df['Player'].astype('category')

        print("تم تهيئة وكيل إحصائيات المباريات بنجاح.")

    def search_player_stat(self, player_name: str, stat_type: str) -> Optional[Any]:
        """
        يحسب مجموع إحصائية معينة للاعب من تفاصيل المباريات.
        :param player_name: اسم اللاعب.
        :param stat_type: نوع الإحصائية (مثل 'xG' أو 'xA' إذا كانت متاحة).
        :return: مجموع الإحصائية أو None.
        """
        if self.df is None or 'Player' not in self.df.columns or 'xG_Value' not in self.df.columns:
            return None

        try:
            # استخدام .loc مع استعلام منطقي مباشر
            player_stats = self.df[self.df['Player'] == player_name]

            if not player_stats.empty:
                # حساب مجموع قيمة xG
                total_xg = player_stats['xG_Value'].sum()
                return total_xg
            else:
                return None
        except Exception as e:
            print(f"خطأ أثناء البحث في إحصائيات المباريات: {e}")
            return None

# ----------------------------------------------------------------------
# 3. وكيل البحث المطور (Advanced Web Search Agent)
# ----------------------------------------------------------------------

class WebSearchAgent:
    """
            وكيل البحث في الويب اذا لم يكن السؤال موجودا في قاعده البيانات المحلية
    """
    def __init__(self):
        if TAVILY_CLIENT:
            print("تم تهيئة وكيل البحث  (Tavily) بنجاح.")
        else:
            print("تحذير: وكيل البحث  (Tavily) غير مهيأ بسبب عدم توفر المكتبة أو مفتاح API.")

    def search(self, query: str) -> Optional[str]:
        """
        يقوم بالبحث في الويب عن الإجابة باستخدام Tavily API.

        :param query: السؤال المراد البحث عنه.
        :return: ملخص للإجابة أو None.
        """
        if not TAVILY_CLIENT:
            return None

        print(f"بدء البحث في الويب (Tavily) عن: {query}")

        try:
            response = TAVILY_CLIENT.search(
                query=query,
                search_depth="advanced", # لزيادة الدقة في RAG
                include_answer=True,      # للحصول على إجابة سريعة ومباشرة من LLM Tavily
                max_results=5             # عدد نتائج البحث
            )

            # 1. استخراج الإجابة المباشرة (إذا كانت متاحة)
            if response.get("answer"):
                return response["answer"]

            # 2. استخراج المحتوى من النتائج (كخيار احتياطي)
            if response.get("results"):
                context = ""
                for result in response["results"]:
                    context += f"المصدر: {result['url']}\nالمحتوى: {result['content']}\n---\n"

                # إرجاع المحتوى المجمع لدمجه في سؤال النموذج المحلي
                return context

            return None

        except Exception as e:
            print(f"خطأ أثناء البحث في Tavily API: {e}")
            return None

# ----------------------------------------------------------------------
# 4. وكيل النموذج (Model Agent) -
# ----------------------------------------------------------------------

class ModelAgent:
    """وكيل متخصص في توليد الإجابة النصية من نموذج RAG المدرب."""

    def __init__(self, model_path: str, model_name: str = "t5-base"):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.model_path = model_path
        self.model_name = model_name
        self._load_model()

    def _load_model(self):
        """تحميل النموذج والمُرمّز (Tokenizer) مع إعدادات LoRA  ."""
        if not torch:
            self.model = MockModel()
            self.tokenizer = MockTokenizer()
            return

        print(f"تحميل النموذج من: {self.model_path}...")

        # إعداد  Quantization
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True

        )

        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        self.model = PeftModel.from_pretrained(base_model, self.model_path)
        self.model.eval()
        print("تم تحميل النموذج والمُرمّز بنجاح.")

    def generate_answer(self, question: str, context: Optional[str] = None) -> str:
        """توليد الإجابة النصية من النموذج."""
        if not self.model or not self.tokenizer:
            return "خطأ في تحميل النموذج. يرجى التحقق من تثبيت المكتبات."

        if context:
            # نستخدم السياق لتعزيز الإجابة (RAG)
            prompt = f"context: {context}\nquestion: {question}"
        else:
            prompt = f"question: {question}"

        if torch:
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=100,
                    num_beams=5,
                    early_stopping=True
                )

            predicted_answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return predicted_answer
        else:
            return self.tokenizer.decode(None, skip_special_tokens=True)

# ----------------------------------------------------------------------
# 5. الوكيل الرئيسي (Master Agent) - مُحسّن لمنطق RAG
# ----------------------------------------------------------------------

class MasterAgent:
    """الوكيل الرئيسي الذي ينسق بين وكلاء البيانات المتخصصين ووكيل النموذج ووكيل البحث."""

    def __init__(self, player_files: List[str], match_files: List[str], stats_files: List[str]):
        # 1. مرحلة إعداد البيانات ودمجها

        df_player = merge_agent_data(player_files, merge_on_column='Player')
        df_match = merge_agent_data(match_files, merge_on_column='MatchID')
        df_stats = merge_agent_data(stats_files, merge_on_column='MatchID')

        # 2. تهيئة الوكلاء المتخصصين
        self.player_agent = PlayerAgent(df_player)
        self.match_agent = MatchAgent(df_match)
        self.stats_agent = MatchStatsAgent(df_stats)

        # 3. تهيئة وكيل البحث
        self.web_search_agent = WebSearchAgent()


        self.model_agent = ModelAgent("/content/drive/MyDrive/t5-finetuned-spanish-league-8bit/checkpoint-5100")

        print("\nتم تهيئة النظام متعدد الوكلاء المتخصصين بنجاح.")

    def _extract_query_info(self, question: str) -> Dict[str, Any]:
        """
        يحلل السؤال لاستخراج المعلومات المطلوبة (لاعب، مقياس، فريق، إلخ).

        """

        metric_keywords = {
            "أهداف": {"metric": "Goals", "agent": "player"},
            "تمريرات حاسمة": {"metric": "Assists", "agent": "player"},
            "مباريات": {"metric": "Games", "agent": "player"},
            "بطاقات صفراء": {"metric": "YellowCards", "agent": "player"},
            "نتيجة مباراة": {"metric": "Result", "agent": "match"},
            "xG": {"metric": "xG", "agent": "stats"},
            "كم عدد": None,
            "ما هو": None
        }

        # 1. استخراج المقياس والوكيل المستهدف
        metric_info = None
        for keyword, info in metric_keywords.items():
            if keyword in question and info:
                metric_info = info
                break

        # 2. استخراج اسم اللاعب (لغرض الاختبار)
        player = None
        known_players_map = {
            "ليفاندوفسكي": "Robert Lewandowski",
            "روبرت ليفاندوفسكي": "Robert Lewandowski",
            "بنزيما": "Karim Benzema",
            "كريم بنزيما": "Karim Benzema",
            "ميسي": "Lionel Messi",
            "ليونيل ميسي": "Lionel Messi",
            "هاري كين": "Harry Kane",
            "Cristhian Stuani": "Cristhian Stuani"
        }

        for ar_name, en_name in known_players_map.items():
            if ar_name in question:
                player = en_name
                break

        # 3. استخراج أسماء الفرق (لغرض الاختبار)
        team_home = None
        team_away = None
        if "مباراة" in question or "نتيجة" in question:
            # منطق بسيط لاستخراج أسماء الفرق (يحتاج إلى تحسين في تطبيق حقيقي)
            if "مانشستر يونايتد" in question and "سوانزي" in question:
                team_home = "Manchester United"
                team_away = "Swansea"

        return {
            "metric_info": metric_info,
            "player": player,
            "team_home": team_home,
            "team_away": team_away
        }

    def _perform_web_search(self, query: str) -> Optional[str]:
        """
        يقوم بالبحث في الويب باستخدام وكيل البحث  (WebSearchAgent).
        """
        return self.web_search_agent.search(query)

    def process_question(self, question: str) -> str:
        """
        المعالجة الكاملة للسؤال باستخدام الوكلاء المتخصصين.
        """
        print(f"\n--- معالجة السؤال: {question} ---")

        # 1. تحليل السؤال لاستخراج البيانات المطلوبة وتحديد الوكيل المستهدف
        extracted_info = self._extract_query_info(question)
        metric_info = extracted_info.get("metric_info")
        player_name = extracted_info.get("player")
        team_home = extracted_info.get("team_home")
        team_away = extracted_info.get("team_away")

        correct_value = None
        agent_used = None

        # 2. استدعاء الوكيل المتخصص المناسب
        if metric_info:
            agent_type = metric_info["agent"]
            metric_name = metric_info["metric"]

            if agent_type == "player" and player_name:
                print(f"استدعاء PlayerAgent للبحث عن {metric_name} للاعب {player_name}")
                correct_value = self.player_agent.search(player_name, metric_name)
                agent_used = "PlayerAgent"

            elif agent_type == "match" and team_home and team_away:
                print(f"استدعاء MatchAgent للبحث عن نتيجة مباراة {team_home} ضد {team_away}")
                home_goals = self.match_agent.search(team_home, team_away, 'Home_Goals')
                away_goals = self.match_agent.search(team_home, team_away, 'Away_Goals')
                if home_goals is not None and away_goals is not None:
                    correct_value = f"{home_goals}-{away_goals}"
                    agent_used = "MatchAgent"

            elif agent_type == "stats" and player_name:
                print(f"استدعاء MatchStatsAgent لحساب مجموع xG للاعب {player_name}")
                correct_value = self.stats_agent.search_player_stat(player_name, metric_name)
                agent_used = "MatchStatsAgent"

        # 3. وكيل البحث  (Web Fallback)
        if correct_value is None:
            print("لم يتم العثور على قيمة صحيحة في البيانات المحلية. سيتم محاولة البحث في الويب.")

            # **استدعاء أداة البحث الفعلية**
            try:
                search_result = self._perform_web_search(question)
                if search_result:
                    correct_value = search_result
                    agent_used = "WebSearchAgent"
                else:
                    print("لم يتم العثور على إجابة من الويب.")
            except Exception as e:
                print(f"خطأ أثناء البحث في الويب: {e}")

        # 4. دمج الإجابة (RAG)
        if correct_value is not None and agent_used != "WebSearchAgent":
            # إذا كانت القيمة من البيانات المحلية (رقمية)
            print(f"القيمة الرقمية الصحيحة من البيانات المحلية: {correct_value}")

            # الحصول على الإجابة النصية من النموذج
            # نمرر السؤال فقط للنموذج ليتولى هو إخراج الإجابة مع علامة المكان [VALUE]
            model_answer = self.model_agent.generate_answer(question)
            print(f"الإجابة النصية من النموذج: {model_answer}")

            # دمج الإجابة: استبدال القيمة الخاطئة بالقيمة الصحيحة
            correct_value_str = str(correct_value)

            # منطق RAG المحسن: استبدال علامة مكان (Placeholder) بالقيمة الصحيحة
            # نفترض أن النموذج المدرب سيخرج [VALUE] كعلامة مكان للقيمة الرقمية
            PLACEHOLDER = "[VALUE]"

            if PLACEHOLDER in model_answer:
                final_answer = model_answer.replace(PLACEHOLDER, correct_value_str, 1)
                print(f"تم استبدال علامة المكان '{PLACEHOLDER}' بالقيمة الصحيحة '{correct_value_str}'.")
            else:
                # إذا لم يجد النموذج علامة المكان، نضيف القيمة الصحيحة إلى الإجابة
                final_answer = f"{model_answer}. القيمة الصحيحة هي: {correct_value_str}"

            return final_answer

        elif correct_value is not None and agent_used == "WebSearchAgent":
            # إذا كانت القيمة من وكيل البحث (نصية)
            # ندمج نتيجة البحث في السياق ونرسلها للنموذج لإنشاء إجابة متماسكة
            context = correct_value
            print(f"إرسال سؤال معزز للنموذج (مع سياق): {question} - السياق: {context[:50]}...")
            final_answer = self.model_agent.generate_answer(question, context=context)
            return final_answer

        else:
            # إذا لم يتم العثور على قيمة رقمية أو نصية، نعتمد على إجابة النموذج فقط
            print("لم يتم العثور على قيمة صحيحة في البيانات الرقمية أو الويب. سيتم استخدام إجابة النموذج.")
            return self.model_agent.generate_answer(question)

def main():
    """الدالة الرئيسية لتشغيل النظام."""

    # 1. تحديد مسارات CSV لكل وكيل
    PLAYER_PATHS = ["/content/players"]
    MATCH_PATHS = ["/content/matches"]
    STATS_PATHS = ["/content/datalis"]

    # 2. التأكد من وجود مجلدات البيانات
    for path in PLAYER_PATHS + MATCH_PATHS + STATS_PATHS:
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            print(f"تم إنشاء المجلد الوهمي: {path}")


    # 3. تشغيل الوكيل الرئيسي
    try:


        agent = MasterAgent(PLAYER_PATHS, MATCH_PATHS, STATS_PATHS)

        # 1. اختبار وكيل اللاعبين (PlayerAgent) - بيانات محلية
        test_question_player = "How many goals did Harry Kane score in the 2015 season?"
        final_result_player = agent.process_question(test_question_player)

        print("\n==================================================")
        print(f"السؤال (PlayerAgent): {test_question_player}")
        print(f"النتيجة النهائية: {final_result_player}")
        print("==================================================")

        # 2. اختبار وكيل المباريات (MatchAgent) - بيانات محلية
        test_question_match = "What was the result of the match between Manchester United and Swansea?"

        final_result_match = agent.process_question(test_question_match)

        print("\n==================================================")
        print(f"السؤال (MatchAgent): {test_question_match}")
        print(f"النتيجة النهائية: {final_result_match}")
        print("==================================================")

        # 3. اختبار وكيل إحصائيات المباريات (MatchStatsAgent) - بيانات محلية
        test_question_stats = "What is the total xG for player Cristhian Stuani?"
        final_result_stats = agent.process_question(test_question_stats)

        print("\n==================================================")
        print(f"السؤال (MatchStatsAgent): {test_question_stats}")
        print(f"النتيجة النهائية: {final_result_stats}")
        print("==================================================")

        # 4. اختبار وكيل البحث  (WebSearchAgent) - بيانات غير موجودة محلياً
        test_question_web = "What is the latest news about Lionel Messi?"
        final_result_web = agent.process_question(test_question_web)

        print("\n==================================================")
        print(f"السؤال (WebSearchAgent): {test_question_web}")
        print(f"النتيجة النهائية: {final_result_web}")
        print("==================================================")

    except Exception as e:
        print(f"\nحدث خطأ فادح أثناء تشغيل الوكيل الرئيسي: {e}")
        print("يرجى التأكد من تثبيت جميع المكتبات وتوفر ملفات CSV في المسارات المحددة.")

if __name__ == "__main__":
    main()
