import random
import itertools
import json
import pickle
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing
from typing import List, Dict, Optional, Tuple

# Basic constants
RANK_CHARS = "23456789TJQKA"
RANK_TO_INT = {r: i+2 for i, r in enumerate(RANK_CHARS)}  # '2'->2 ... 'A'->14
INT_TO_RANK = {v: k for k, v in RANK_TO_INT.items()}
SUITS = "cdhs"  # clubs c, diamonds d, hearts h, spades s

def make_deck():
    """Generate a full deck of cards"""
    return [r + s for r in RANK_CHARS for s in SUITS]

def card_rank(card):
    """Get the rank of a card"""
    return RANK_TO_INT[card[0]]

def parse_cards(str_list):
    """Simple input card validation, e.g. ['As','Kd'].""" 
    if isinstance(str_list, str):
        str_list = str_list.split()
    
    out = []
    for c in str_list:
        c = c.strip().upper()
        if len(c) != 2:
            raise ValueError(f"Invalid card format: {c} (should be like 'As', 'Kd')")
        if c[0] not in RANK_CHARS or c[1].lower() not in SUITS:
            raise ValueError(f"Card does not exist: {c} (Ranks: {RANK_CHARS}, Suits: c♣ d♦ h♥ s♠)")
        out.append(c[0] + c[1].lower())
    
    if len(set(out)) != len(out):
        raise ValueError("Duplicate cards in input")
    return out

def evaluate_5(cards5):
    """Evaluate 5 cards, return comparable rank tuple. cards5: ['As','Kd',...]."""
    ranks = sorted([card_rank(c) for c in cards5], reverse=True)
    # Count duplicates
    counts = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    # Sort by (count, rank) for main sequence
    count_sorted = sorted(counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    # Flush check
    suits = [c[1] for c in cards5]
    is_flush = len(set(suits)) == 1
    # Straight check
    unique_ranks = sorted(set(ranks), reverse=True)
    is_straight = False
    top_straight_high = None
    if len(unique_ranks) >= 5:
        # Normal straight
        if unique_ranks[0] - unique_ranks[4] == 4 and len(unique_ranks) == 5:
            is_straight = True
            top_straight_high = unique_ranks[0]
        else:
            # Wheel: A(14),5,4,3,2 => treat as 5-high straight
            if set([14, 5, 4, 3, 2]) == set(unique_ranks):
                is_straight = True
                top_straight_high = 5
    # Pattern: e.g. Four of a Kind: (4,1), Full House: (3,2), etc.
    pattern = sorted([v for v in counts.values()], reverse=True)
    # Straight Flush
    if is_flush and is_straight:
        return (8, top_straight_high)
    # Four of a Kind
    if pattern == [4,1]:
        four_rank = count_sorted[0][0]
        kicker = count_sorted[1][0]
        return (7, four_rank, kicker)
    # Full House
    if pattern == [3,2]:
        three_rank = count_sorted[0][0]
        pair_rank = count_sorted[1][0]
        return (6, three_rank, pair_rank)
    # Flush
    if is_flush:
        return (5, ranks)
    # Straight
    if is_straight:
        return (4, top_straight_high)
    # Three of a kind
    if pattern == [3,1,1]:
        three_rank = count_sorted[0][0]
        kickers = [count_sorted[1][0], count_sorted[2][0]]
        return (3, three_rank, sorted(kickers, reverse=True))
    # Two Pair
    if pattern == [2,2,1]:
        pair_high = max([r for r, c in counts.items() if c == 2])
        pair_low = min([r for r, c in counts.items() if c == 2])
        kicker = [r for r, c in counts.items() if c == 1][0]
        return (2, pair_high, pair_low, kicker)
    # One Pair
    if pattern == [2,1,1,1]:
        pair_rank = [r for r, c in counts.items() if c == 2][0]
        kickers = sorted([r for r, c in counts.items() if c == 1], reverse=True)
        return (1, pair_rank, kickers)
    # High Card
    return (0, ranks)

def best_hand_rank_7(cards7):
    """Pick best 5 out of 7 cards. Return rank tuple."""
    best = None
    for combo in itertools.combinations(cards7, 5):
        r = evaluate_5(list(combo))
        if best is None or r > best:
            best = r
    return best

def simulate_equity(hero_cards, board_cards, num_players, iterations=50000):
    """
    Basic equity calculation
    """
    if num_players < 2:
        raise ValueError("At least 2 players required")
    
    hero_cards = parse_cards(hero_cards) if isinstance(hero_cards, (list, str)) else hero_cards
    board_cards = parse_cards(board_cards) if isinstance(board_cards, (list, str)) else board_cards
    
    if len(hero_cards) != 2:
        raise ValueError("Hero must have exactly 2 cards")
    if len(board_cards) > 5:
        raise ValueError("Board cards cannot exceed 5")
    
    used = set(hero_cards + board_cards)
    deck = [c for c in make_deck() if c not in used]
    needed_board = 5 - len(board_cards)
    opponents = num_players - 1
    wins = ties = losses = 0

    for _ in range(iterations):
        random.shuffle(deck)
        draw_index = 0

        # Fill board
        board_fill = board_cards[:]
        if needed_board > 0:
            board_fill += deck[draw_index: draw_index + needed_board]
            draw_index += needed_board

        # Deal to opponents
        opp_holes = []
        for _op in range(opponents):
            opp_holes.append(deck[draw_index: draw_index + 2])
            draw_index += 2

        hero_rank = best_hand_rank_7(hero_cards + board_fill)
        hero_best_vs_all = True
        hero_tie_count = 0
        for oh in opp_holes:
            opp_rank = best_hand_rank_7(oh + board_fill)
            if opp_rank > hero_rank:
                hero_best_vs_all = False
                hero_tie_count = 0
                break
            elif opp_rank == hero_rank:
                hero_tie_count += 1
        if hero_best_vs_all:
            if hero_tie_count == 0:
                wins += 1
            else:
                ties += 1
        else:
            losses += 1

    total = wins + ties + losses
    equity = (wins + ties/2) / total if total else 0.0
    return {
        "iterations": total,
        "win": wins,
        "tie": ties,
        "lose": losses,
        "equity": equity
    }

# ...existing code...

class HandEquityPreprocessor:
    """Hand equity preprocessor"""

    def __init__(self, cache_dir="equity_cache"):
        self.cache_dir = cache_dir
        self.equity_tables = {}
        self.hand_rankings = {}

        os.makedirs(cache_dir, exist_ok=True)

    def normalize_hand(self, card1, card2):
        """Standardize hand representation (suited/offsuit, sorted by rank)"""
        r1, s1 = card1[0], card1[1]
        r2, s2 = card2[0], card2[1]
        rank1 = RANK_TO_INT[r1]
        rank2 = RANK_TO_INT[r2]
        if rank1 < rank2:
            r1, r2 = r2, r1
            s1, s2 = s2, s1
        if s1 == s2:
            return f"{r1}{r2}s"
        else:
            return f"{r1}{r2}o"

    def get_all_starting_hands(self):
        """Get all 169 starting hand combinations"""
        hands = set()
        deck = make_deck()
        for card1, card2 in itertools.combinations(deck, 2):
            normalized = self.normalize_hand(card1, card2)
            hands.add(normalized)
        return sorted(list(hands))

    def hand_to_cards(self, hand_str):
        """Convert standardized hand to specific cards"""
        if hand_str.endswith('s'):
            r1, r2 = hand_str[0], hand_str[1]
            return [r1 + 'h', r2 + 'h']
        else:
            r1, r2 = hand_str[0], hand_str[1]
            return [r1 + 'h', r2 + 'd']

    def calculate_single_hand_equity(self, args):
        """Calculate equity for a single hand (for multiprocessing)"""
        hand_str, num_players, iterations = args
        try:
            cards = self.hand_to_cards(hand_str)
            result = simulate_equity(cards, [], num_players, iterations)
            return hand_str, result['equity']
        except Exception as e:
            print(f"Error calculating {hand_str}: {e}")
            return hand_str, 0.0

    def precompute_preflop_equity(self, max_players=10, iterations=50000, use_multiprocess=True):
        """Precompute preflop equity for all hands"""
        print("🚀 Starting preflop equity table precomputation...")
        all_hands = self.get_all_starting_hands()
        print(f"📊 Total {len(all_hands)} starting hands")
        for num_players in range(2, max_players + 1):
            cache_file = os.path.join(self.cache_dir, f"preflop_{num_players}p.pkl")
            if os.path.exists(cache_file):
                print(f"⏭️  {num_players}-player table cache exists, skipping")
                continue
            print(f"\n🎯 Calculating {num_players}-player table equity...")
            start_time = time.time()
            if use_multiprocess and num_players <= 6:
                tasks = [(hand, num_players, iterations) for hand in all_hands]
                equity_table = {}
                with ProcessPoolExecutor(max_workers=min(8, multiprocessing.cpu_count())) as executor:
                    for hand, equity in executor.map(self.calculate_single_hand_equity, tasks):
                        equity_table[hand] = equity
            else:
                equity_table = self._single_process_calculation(all_hands, num_players, iterations)
            with open(cache_file, 'wb') as f:
                pickle.dump(equity_table, f)
            elapsed = time.time() - start_time
            print(f"✅ {num_players}-player table done! Time: {elapsed:.1f}s")
            sorted_hands = sorted(equity_table.items(), key=lambda x: x[1], reverse=True)
            print(f"🏆 Top 10 hands:")
            for i, (hand, equity) in enumerate(sorted_hands[:10]):
                print(f"  {i+1:2d}. {hand:4s} - {equity:.1%}")

    def _single_process_calculation(self, all_hands, num_players, iterations):
        """Single process calculation"""
        equity_table = {}
        for i, hand in enumerate(all_hands):
            if i % 20 == 0:
                print(f"  Progress: {i}/{len(all_hands)} ({i/len(all_hands)*100:.1f}%)")
            cards = self.hand_to_cards(hand)
            result = simulate_equity(cards, [], num_players, iterations)
            equity_table[hand] = result['equity']
        return equity_table

    def load_preflop_equity(self, num_players):
        """Load precomputed preflop equity"""
        if num_players in self.equity_tables:
            return self.equity_tables[num_players]
        cache_file = os.path.join(self.cache_dir, f"preflop_{num_players}p.pkl")
        if not os.path.exists(cache_file):
            print(f"❌ {num_players}-player equity table not found, please precompute first")
            return None
        try:
            with open(cache_file, 'rb') as f:
                equity_table = pickle.load(f)
            self.equity_tables[num_players] = equity_table
            print(f"✅ Loaded {num_players}-player equity table ({len(equity_table)} hands)")
            return equity_table
        except Exception as e:
            print(f"❌ Failed to load cache file: {e}")
            return None

    def get_hand_equity(self, card1, card2, num_players):
        """Quickly query hand equity"""
        normalized_hand = self.normalize_hand(card1, card2)
        equity_table = self.load_preflop_equity(num_players)
        if not equity_table:
            return None
        return equity_table.get(normalized_hand, 0.0)

    def get_hand_ranking(self, num_players):
        """Get hand ranking"""
        equity_table = self.load_preflop_equity(num_players)
        if not equity_table:
            return None
        sorted_hands = sorted(equity_table.items(), key=lambda x: x[1], reverse=True)
        ranking = {}
        for i, (hand, equity) in enumerate(sorted_hands):
            ranking[hand] = {
                'rank': i + 1,
                'equity': equity,
                'percentile': (len(sorted_hands) - i) / len(sorted_hands)
            }
        return ranking

    def analyze_hand_strength(self, card1, card2, num_players):
        """Analyze hand strength"""
        normalized_hand = self.normalize_hand(card1, card2)
        ranking = self.get_hand_ranking(num_players)
        if not ranking or normalized_hand not in ranking:
            return None
        info = ranking[normalized_hand]
        if info['percentile'] >= 0.9:
            strength = "Top"
            color = "🔥"
        elif info['percentile'] >= 0.75:
            strength = "Strong"
            color = "💪"
        elif info['percentile'] >= 0.5:
            strength = "Medium"
            color = "👍"
        elif info['percentile'] >= 0.25:
            strength = "Weak"
            color = "⚠️"
        else:
            strength = "Very Weak"
            color = "❌"
        return {
            'hand': normalized_hand,
            'equity': info['equity'],
            'rank': info['rank'],
            'percentile': info['percentile'],
            'strength': strength,
            'color': color,
            'total_hands': len(ranking)
        }

    def export_equity_table(self, num_players, format='json'):
        """Export equity table"""
        equity_table = self.load_preflop_equity(num_players)
        if not equity_table:
            return
        if format == 'json':
            filename = f"preflop_equity_{num_players}p.json"
            with open(filename, 'w', encoding='utf-8') as f:
                sorted_data = sorted(equity_table.items(), key=lambda x: x[1], reverse=True)
                json.dump(sorted_data, f, indent=2, ensure_ascii=False)
            print(f"✅ Exported to {filename}")
        elif format == 'csv':
            filename = f"preflop_equity_{num_players}p.csv"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("Hand,Equity,Rank\n")
                sorted_data = sorted(equity_table.items(), key=lambda x: x[1], reverse=True)
                for i, (hand, equity) in enumerate(sorted_data):
                    f.write(f"{hand},{equity},{i+1}\n")
            print(f"✅ Exported to {filename}")

    def show_top_hands(self, num_players, top_n=20):
        """Show top hand rankings"""
        equity_table = self.load_preflop_equity(num_players)
        if not equity_table:
            return
        sorted_hands = sorted(equity_table.items(), key=lambda x: x[1], reverse=True)
        print(f"\n🏆 Top {top_n} hands for {num_players}-player table:")
        print("=" * 40)
        for i, (hand, equity) in enumerate(sorted_hands[:top_n]):
            print(f"{i+1:2d}. {hand:4s} - {equity:.1%}")

    def compare_hands(self, hands_list, num_players):
        """Compare multiple hands"""
        equity_table = self.load_preflop_equity(num_players)
        if not equity_table:
            return
        comparisons = []
        for hand_input in hands_list:
            try:
                if len(hand_input) == 2:
                    normalized = self.normalize_hand(hand_input[0], hand_input[1])
                else:
                    normalized = hand_input
                equity = equity_table.get(normalized, 0.0)
                comparisons.append((normalized, equity))
            except:
                print(f"❌ Cannot parse hand: {hand_input}")
        comparisons.sort(key=lambda x: x[1], reverse=True)
        print(f"\n📊 Hand comparison ({num_players}-player table):")
        print("=" * 30)
        for i, (hand, equity) in enumerate(comparisons):
            print(f"{i+1}. {hand:4s} - {equity:.1%}")

class PokerGame:
    """基础德州扑克游戏类"""
    
    def __init__(self):
        self.reset_game()
        self.hand_type_names = {
            8: "同花顺", 7: "四条", 6: "葫芦", 5: "同花", 
            4: "顺子", 3: "三条", 2: "两对", 1: "一对", 0: "高牌"
        }
        
    def reset_game(self):
        """重置游戏状态"""
        self.hero_cards = []
        self.board_cards = []
        self.num_players = 2
        self.stage = "preflop"  # preflop, flop, turn, river
        self.used_cards = set()
        self.equity_history = []
        
    def set_players(self, num_players: int):
        """设置玩家数量"""
        if num_players < 2 or num_players > 10:
            raise ValueError("玩家数量必须在2-10之间")
        self.num_players = num_players
        print(f"✓ 设置玩家数量: {num_players}人")
        
    def set_hero_cards(self, cards: List[str]):
        """设置英雄手牌"""
        try:
            parsed_cards = parse_cards(cards)
            if len(parsed_cards) != 2:
                raise ValueError("手牌必须是2张")
            
            # 检查是否与已有牌重复
            for card in parsed_cards:
                if card in self.used_cards:
                    raise ValueError(f"牌 {card} 已经被使用")
            
            self.hero_cards = parsed_cards
            self.used_cards.update(parsed_cards)
            self.stage = "preflop"
            
            print(f"✓ 设置手牌: {' '.join(self.hero_cards)}")
            self._calculate_and_display_equity()
            
        except ValueError as e:
            print(f"❌ 错误: {e}")
            
    def add_flop(self, cards: List[str]):
        """添加翻牌"""
        try:
            parsed_cards = parse_cards(cards)
            if len(parsed_cards) != 3:
                raise ValueError("翻牌必须是3张")
                
            for card in parsed_cards:
                if card in self.used_cards:
                    raise ValueError(f"牌 {card} 已经被使用")
            
            if not self.hero_cards:
                raise ValueError("请先设置手牌")
                
            self.board_cards = parsed_cards
            self.used_cards.update(parsed_cards)
            self.stage = "flop"
            
            print(f"✓ 翻牌: {' '.join(self.board_cards)}")
            self._calculate_and_display_equity()
            
        except ValueError as e:
            print(f"❌ 错误: {e}")
            
    def add_turn(self, card: str):
        """添加转牌"""
        try:
            parsed_card = parse_cards([card])[0]
            
            if parsed_card in self.used_cards:
                raise ValueError(f"牌 {parsed_card} 已经被使用")
                
            if len(self.board_cards) != 3:
                raise ValueError("请先设置翻牌")
                
            self.board_cards.append(parsed_card)
            self.used_cards.add(parsed_card)
            self.stage = "turn"
            
            print(f"✓ 转牌: {parsed_card}")
            print(f"  公共牌: {' '.join(self.board_cards)}")
            self._calculate_and_display_equity()
            
        except ValueError as e:
            print(f"❌ 错误: {e}")
            
    def add_river(self, card: str):
        """添加河牌"""
        try:
            parsed_card = parse_cards([card])[0]
            
            if parsed_card in self.used_cards:
                raise ValueError(f"牌 {parsed_card} 已经被使用")
                
            if len(self.board_cards) != 4:
                raise ValueError("请先设置转牌")
                
            self.board_cards.append(parsed_card)
            self.used_cards.add(parsed_card)
            self.stage = "river"
            
            print(f"✓ 河牌: {parsed_card}")
            print(f"  公共牌: {' '.join(self.board_cards)}")
            self._calculate_and_display_equity()
            
        except ValueError as e:
            print(f"❌ 错误: {e}")
    def _calculate_equity(self, iterations=20000):
        """计算当前胜率"""
        if not self.hero_cards:
            return None
            
        try:
            result = simulate_equity(self.hero_cards, self.board_cards, self.num_players, iterations)
            
            # 计算手牌类型分布
            used = set(self.hero_cards + self.board_cards)
            deck = [c for c in make_deck() if c not in used]
            needed_board = 5 - len(self.board_cards)
            
            hero_hand_types = {i: 0 for i in range(9)}
            
            for _ in range(min(iterations, 10000)):  # 限制手牌类型统计的迭代次数
                random.shuffle(deck)
                board_fill = self.board_cards[:]
                if needed_board > 0:
                    board_fill += deck[:needed_board]
                
                hero_rank = best_hand_rank_7(self.hero_cards + board_fill)
                hero_hand_types[hero_rank[0]] += 1
            
            # 计算手牌类型概率
            hand_probabilities = {}
            total_samples = sum(hero_hand_types.values())
            for hand_type, count in hero_hand_types.items():
                if count > 0:
                    hand_probabilities[self.hand_type_names[hand_type]] = count / total_samples
            
            result['hand_probabilities'] = hand_probabilities
            return result
            
        except Exception as e:
            print(f"❌ 计算胜率时出错: {e}")
            return None
    
    def _calculate_and_display_equity(self):
        """计算并显示胜率信息"""
        print("🔄 计算中...")
        start_time = time.time()
        
        result = self._calculate_equity()
        if not result:
            return
            
        calc_time = time.time() - start_time
        
        # 保存历史
        self.equity_history.append({
            "stage": self.stage,
            "equity": result["equity"],
            "cards": self.hero_cards + self.board_cards
        })
        
        print(f"\n📊 【{self.stage.upper()}阶段胜率分析】 ({self.num_players}人桌)")
        print(f"⚡ 计算时间: {calc_time:.2f}秒 ({result['iterations']:,}次模拟)")
        print(f"🎯 胜率: {result['equity']:.1%}")
        print(f"   获胜: {result['win']/result['iterations']:.1%}")
        print(f"   平局: {result['tie']/result['iterations']:.1%}")
        print(f"   失败: {result['lose']/result['iterations']:.1%}")
        
        # 显示可能的牌型
        if 'hand_probabilities' in result and result['hand_probabilities']:
            print(f"\n🃏 可能牌型分布:")
            sorted_hands = sorted(result['hand_probabilities'].items(), 
                                key=lambda x: x[1], reverse=True)
            for hand_type, prob in sorted_hands[:5]:  # 只显示前5种
                print(f"   {hand_type}: {prob:.1%}")
        
        # 给出建议
        self._give_suggestion(result['equity'])
        
        # 显示胜率变化
        if len(self.equity_history) > 1:
            prev_equity = self.equity_history[-2]['equity']
            change = result['equity'] - prev_equity
            if abs(change) > 0.01:  # 变化超过1%才显示
                trend = "📈" if change > 0 else "📉"
                print(f"{trend} 胜率变化: {change:+.1%}")
        
        print("-" * 50)
    
    def _give_suggestion(self, equity):
        """根据胜率给出建议"""
        if equity >= 0.8:
            suggestion = "🔥 超强牌！建议大力加注"
        elif equity >= 0.6:
            suggestion = "💪 强牌，建议加注"
        elif equity >= 0.4:
            suggestion = "👍 中等牌力，可跟注或小注"
        elif equity >= 0.25:
            suggestion = "⚠️  弱牌，谨慎行动"
        else:
            suggestion = "❌ 很弱，建议弃牌"
            
        print(f"💡 建议: {suggestion}")
    def show_status(self):
        """显示当前游戏状态"""
        print(f"\n📋 当前游戏状态:")
        print(f"   阶段: {self.stage}")
        print(f"   玩家数: {self.num_players}")
        print(f"   手牌: {' '.join(self.hero_cards) if self.hero_cards else '未设置'}")
        print(f"   公共牌: {' '.join(self.board_cards) if self.board_cards else '无'}")
        if self.equity_history:
            print(f"   当前胜率: {self.equity_history[-1]['equity']:.1%}")
    
    def show_equity_history(self):
        """显示胜率变化历史"""
        if not self.equity_history:
            print("❌ 暂无胜率历史")
            return
            
        print(f"\n📈 胜率变化历史:")
        print("=" * 40)
        for i, entry in enumerate(self.equity_history):
            stage_name = entry['stage'].upper()
            equity = entry['equity']
            
            if i > 0:
                prev_equity = self.equity_history[i-1]['equity']
                change = equity - prev_equity
                trend = "📈" if change > 0 else "📉" if change < 0 else "➡️"
                print(f"{stage_name:8s}: {equity:.1%} {trend} ({change:+.1%})")
            else:
                print(f"{stage_name:8s}: {equity:.1%}")
    
    def show_help(self):
        """显示帮助信息"""
        print("""
🎮 德州扑克智能胜率计算器 - 命令帮助

基本命令:
  players <数量>     - 设置玩家数量 (2-10)
  hand <牌1> <牌2>   - 设置手牌 (如: hand As Kd)
  flop <牌1> <牌2> <牌3> - 设置翻牌 (如: flop Ah 7c Ts)
  turn <牌>          - 添加转牌 (如: turn 9d)
  river <牌>         - 添加河牌 (如: river Qh)

查看命令:
  status             - 显示当前游戏状态
  history            - 显示胜率变化历史
  help               - 显示此帮助信息

控制命令:
  reset              - 重置游戏
  quit               - 退出程序

牌的格式: 点数(2-9,T,J,Q,K,A) + 花色(c♣,d♦,h♥,s♠)
例如: As(黑桃A), Kd(方块K), Th(红桃10), 7c(梅花7)
        """)
class EnhancedPokerGame(PokerGame):
    """增强版德州扑克游戏类，集成预处理功能"""
    
    def __init__(self):
        super().__init__()
        self.preprocessor = HandEquityPreprocessor()
        
    def set_hero_cards(self, cards: List[str]):
        """增强版设置手牌，包含预计算查询"""
        try:
            parsed_cards = parse_cards(cards)
            if len(parsed_cards) != 2:
                raise ValueError("手牌必须是2张")
            
            for card in parsed_cards:
                if card in self.used_cards:
                    raise ValueError(f"牌 {card} 已经被使用")
            
            self.hero_cards = parsed_cards
            self.used_cards.update(parsed_cards)
            self.stage = "preflop"
            
            print(f"✓ 设置手牌: {' '.join(self.hero_cards)}")
            
            # 显示预计算的手牌分析
            self._show_precomputed_analysis()
            
            # 然后进行实时计算
            self._calculate_and_display_equity()
            
        except ValueError as e:
            print(f"❌ 错误: {e}")
    
    def _show_precomputed_analysis(self):
        """显示预计算的手牌分析"""
        if len(self.hero_cards) != 2:
            return
            
        analysis = self.preprocessor.analyze_hand_strength(
            self.hero_cards[0], self.hero_cards[1], self.num_players
        )
        
        if analysis:
            print(f"\n📋 【预计算手牌分析】")
            print(f"{analysis['color']} 手牌类型: {analysis['hand']}")
            print(f"🎯 翻牌前胜率: {analysis['equity']:.1%}")
            print(f"🏆 排名: {analysis['rank']}/{analysis['total_hands']} (前{analysis['percentile']:.1%})")
            print(f"💪 强度评级: {analysis['strength']}")
        else:
            print("⚠️  未找到预计算数据，建议先运行预计算")
    
    def compare_with_other_hands(self, other_hands):
        """与其他手牌比较"""
        if not self.hero_cards:
            print("❌ 请先设置手牌")
            return
            
        current_hand = self.preprocessor.normalize_hand(self.hero_cards[0], self.hero_cards[1])
        all_hands = [current_hand] + other_hands
        
        print(f"\n🆚 手牌对比 (当前: {current_hand}):")
        self.preprocessor.compare_hands(all_hands, self.num_players)
    
    def show_range_analysis(self, hand_range):
        """显示手牌范围分析"""
        print(f"\n📊 手牌范围分析 ({self.num_players}人桌):")
        
        total_equity = 0
        valid_hands = 0
        
        for hand in hand_range:
            equity = self.preprocessor.get_hand_equity(hand[0], hand[1], self.num_players)
            if equity is not None:
                analysis = self.preprocessor.analyze_hand_strength(hand[0], hand[1], self.num_players)
                if analysis:
                    print(f"  {analysis['hand']:4s} - {equity:.1%} {analysis['color']}")
                    total_equity += equity
                    valid_hands += 1
        
        if valid_hands > 0:
            avg_equity = total_equity / valid_hands
            print(f"\n📈 平均胜率: {avg_equity:.1%}")
def main_with_preprocessing():
    """带预处理功能的主程序"""
    print("🎰 德州扑克智能胜率计算器 (增强版)")
    print("=" * 50)
    
    # 初始化预处理器
    preprocessor = HandEquityPreprocessor()
    
    while True:
        print("\n选择模式:")
        print("1. 预计算胜率表")
        print("2. 开始游戏 (使用预计算)")
        print("3. 查询单个手牌")
        print("4. 手牌对比")
        print("5. 查看排行榜")
        print("6. 导出胜率表")
        print("7. 退出")
        
        choice = input("\n请选择 (1-7): ").strip()
        
        if choice == '1':
            print("\n🚀 开始预计算...")
            max_players = int(input("最大玩家数 (2-10, 默认6): ") or "6")
            iterations = int(input("每手牌模拟次数 (默认50000): ") or "50000")
            
            preprocessor.precompute_preflop_equity(
                max_players=max_players, 
                iterations=iterations,
                use_multiprocess=True
            )
            
        elif choice == '2':
            game = EnhancedPokerGame()
            print("\n🎮 进入游戏模式")
            print("输入 'help' 查看命令帮助")
            
            # 游戏循环
            while True:
                try:
                    user_input = input("\n> ").strip()
                    if user_input == 'quit':
                        break
                    elif user_input == 'help':
                        game.show_help()
                    elif user_input == 'status':
                        game.show_status()
                    elif user_input == 'history':
                        game.show_equity_history()
                    elif user_input == 'reset':
                        game.reset_game()
                        print("✓ 游戏已重置")
                    elif user_input.startswith('players '):
                        try:
                            num = int(user_input.split()[1])
                            game.set_players(num)
                        except (IndexError, ValueError):
                            print("❌ 格式: players <数量>")
                    elif user_input.startswith('hand '):
                        try:
                            cards = user_input.split()[1:3]
                            if len(cards) != 2:
                                print("❌ 格式: hand <牌1> <牌2>")
                            else:
                                game.set_hero_cards(cards)
                        except IndexError:
                            print("❌ 格式: hand <牌1> <牌2>")
                    elif user_input.startswith('flop '):
                        try:
                            cards = user_input.split()[1:4]
                            if len(cards) != 3:
                                print("❌ 格式: flop <牌1> <牌2> <牌3>")
                            else:
                                game.add_flop(cards)
                        except IndexError:
                            print("❌ 格式: flop <牌1> <牌2> <牌3>")
                    elif user_input.startswith('turn '):
                        try:
                            card = user_input.split()[1]
                            game.add_turn(card)
                        except IndexError:
                            print("❌ 格式: turn <牌>")
                    elif user_input.startswith('river '):
                        try:
                            card = user_input.split()[1]
                            game.add_river(card)
                        except IndexError:
                            print("❌ 格式: river <牌>")
                    elif user_input.startswith('compare '):
                        try:
                            hands = user_input.split()[1:]
                            game.compare_with_other_hands(hands)
                        except:
                            print("❌ 格式: compare <手牌1> <手牌2> ...")
                    else:
                        print("❌ 未知命令，输入 'help' 查看帮助")
                        
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"❌ 发生错误: {e}")
                    
        elif choice == '3':
            print("\n🔍 查询手牌胜率")
            try:
                cards_input = input("输入手牌 (如: As Kd): ").strip().split()
                num_players = int(input("玩家数量 (2-10): ") or "6")
                
                if len(cards_input) != 2:
                    print("❌ 请输入两张牌")
                    continue
                    
                analysis = preprocessor.analyze_hand_strength(
                    cards_input[0], cards_input[1], num_players
                )
                
                if analysis:
                    print(f"\n📊 【{' '.join(cards_input)} 分析结果】")
                    print(f"{analysis['color']} 标准化: {analysis['hand']}")
                    print(f"🎯 胜率: {analysis['equity']:.1%}")
                    print(f"🏆 排名: {analysis['rank']}/{analysis['total_hands']}")
                    print(f"📈 百分位: 前{analysis['percentile']:.1%}")
                    print(f"💪 评级: {analysis['strength']}")
                else:
                    print("❌ 未找到数据，请先预计算")
                    
            except Exception as e:
                print(f"❌ 错误: {e}")
                
        elif choice == '4':
            print("\n🆚 手牌对比")
            try:
                hands_input = input("输入多个手牌 (如: AAs KKo QJs): ").strip().split()
                num_players = int(input("玩家数量 (2-10): ") or "6")
                
                if len(hands_input) < 2:
                    print("❌ 请输入至少两个手牌")
                    continue
                    
                preprocessor.compare_hands(hands_input, num_players)
                
            except Exception as e:
                print(f"❌ 错误: {e}")
                
        elif choice == '5':
            print("\n🏆 查看排行榜")
            try:
                num_players = int(input("玩家数量 (2-10): ") or "6")
                top_n = int(input("显示前多少名 (默认20): ") or "20")
                
                preprocessor.show_top_hands(num_players, top_n)
                
            except Exception as e:
                print(f"❌ 错误: {e}")
                
        elif choice == '6':
            print("\n📤 导出胜率表")
            try:
                num_players = int(input("玩家数量 (2-10): "))
                format_type = input("格式 (json/csv, 默认json): ").strip() or "json"
                
                preprocessor.export_equity_table(num_players, format_type)
                
            except Exception as e:
                print(f"❌ 错误: {e}")
                
        elif choice == '7':
            print("👋 再见！")
            break
        else:
            print("❌ 无效选择")

def main_simple():
    """简单模式主程序（不使用预计算）"""
    print("🎰 德州扑克胜率计算器 (简单版)")
    print("=" * 40)
    
    game = PokerGame()
    print("输入 'help' 查看命令帮助")
    
    while True:
        try:
            user_input = input("\n> ").strip()
            if user_input == 'quit':
                break
            elif user_input == 'help':
                game.show_help()
            elif user_input == 'status':
                game.show_status()
            elif user_input == 'history':
                game.show_equity_history()
            elif user_input == 'reset':
                game.reset_game()
                print("✓ 游戏已重置")
            elif user_input.startswith('players '):
                try:
                    num = int(user_input.split()[1])
                    game.set_players(num)
                except (IndexError, ValueError):
                    print("❌ 格式: players <数量>")
            elif user_input.startswith('hand '):
                try:
                    cards = user_input.split()[1:3]
                    if len(cards) != 2:
                        print("❌ 格式: hand <牌1> <牌2>")
                    else:
                        game.set_hero_cards(cards)
                except IndexError:
                    print("❌ 格式: hand <牌1> <牌2>")
            elif user_input.startswith('flop '):
                try:
                    cards = user_input.split()[1:4]
                    if len(cards) != 3:
                        print("❌ 格式: flop <牌1> <牌2> <牌3>")
                    else:
                        game.add_flop(cards)
                except IndexError:
                    print("❌ 格式: flop <牌1> <牌2> <牌3>")
            elif user_input.startswith('turn '):
                try:
                    card = user_input.split()[1]
                    game.add_turn(card)
                except IndexError:
                    print("❌ 格式: turn <牌>")
            elif user_input.startswith('river '):
                try:
                    card = user_input.split()[1]
                    game.add_river(card)
                except IndexError:
                    print("❌ 格式: river <牌>")
            else:
                print("❌ 未知命令，输入 'help' 查看帮助")
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ 发生错误: {e}")

if __name__ == "__main__":
    # 选择运行模式
    print("🎰 德州扑克智能胜率计算器")
    print("1. 增强版 (支持预计算)")
    print("2. 简单版 (实时计算)")
    
    mode = input("选择模式 (1/2, 默认1): ").strip() or "1"
    
    if mode == "1":
        main_with_preprocessing()
    else:
        main_simple()
