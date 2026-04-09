from manim import *

# Frame: 14.222 units wide × 8 units tall (landscape 1920×1080)
F = 36


class TopologiaWhiteboard(Scene):
    def construct(self):

        # ══════════════════════════════════════════
        # SCENE 1 – Open Ball
        # ══════════════════════════════════════════

        dot   = Dot(color=RED)
        lbl_x = MathTex("x", font_size=F).next_to(dot, DOWN, buff=0.12)
        rad   = Line(ORIGIN, RIGHT * 1.8)
        lbl_e = MathTex(r"\varepsilon", font_size=F).next_to(rad, UP, buff=0.1)
        circ  = DashedVMobject(Circle(radius=1.8, color=WHITE), num_dashes=32)
        form  = MathTex(
            r"B_\varepsilon(x) = \{y : d(x,y) < \varepsilon\}", font_size=F
        )

        ball_grp = VGroup(dot, lbl_x, rad, lbl_e, circ)
        ball_grp.center().shift(UP * 0.5)
        form.next_to(ball_grp, DOWN, buff=0.4)

        self.play(Create(rad), Write(lbl_e), run_time=1.5)
        self.play(Create(dot), Write(lbl_x), Create(circ), run_time=2)
        self.play(Write(form), run_time=2)
        self.wait(1.5)
        self.play(FadeOut(VGroup(ball_grp, form)))

        # ══════════════════════════════════════════
        # SCENE 2 – Definition
        # ══════════════════════════════════════════

        d = [
            MathTex(r"(X,\tau),\quad\tau\subseteq\mathcal{P}(X)", font_size=F),
            MathTex(r"\text{i)}\;\emptyset\in\tau,\;X\in\tau", font_size=F),
            MathTex(
                r"\text{ii) Si }U_\gamma\in\tau\;\forall\,\gamma\in\Gamma,"
                r"\;\bigcup_{\gamma}U_\gamma\in\tau",
                font_size=F
            ),
            MathTex(r"\text{iii) Si }U,V\in\tau\;\Rightarrow\;U\cap V\in\tau", font_size=F),
            MathTex(r"(X,\tau)\text{ es espacio topológico}", font_size=F),
        ]
        def_grp = VGroup(*d).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        def_grp.center()
        box = SurroundingRectangle(def_grp, color=BLUE, buff=0.22, corner_radius=0.1)
        full_def = VGroup(def_grp, box)

        for item in d:
            self.play(Write(item), run_time=1)
        self.play(Create(box))
        self.wait(1)

        # Shrink to side panel pinned to left
        self.play(full_def.animate.scale(4.5 / full_def.width).to_edge(LEFT, buff=0.2))
        right_x = (full_def.get_right()[0] + 7.0) / 2  # centre of right panel

        # ══════════════════════════════════════════
        # SCENE 3 – X = ∅
        # ══════════════════════════════════════════

        s3 = VGroup(
            MathTex(r"X=\emptyset\;\Rightarrow\;\mathcal{P}(X)=\{\emptyset\}", font_size=F),
            MathTex(r"\text{i)}\;\emptyset\in\tau,\;X=\emptyset\in\tau\;\checkmark", font_size=F),
            MathTex(r"\text{ii)}\;\checkmark\qquad\text{iii)}\;\checkmark", font_size=F),
            MathTex(
                r"(\emptyset,\mathcal{P}(\emptyset))\text{ es espacio topológico}",
                font_size=F
            ).set_color(YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        s3.move_to(RIGHT * right_x)

        for mob in s3:
            self.play(Write(mob), run_time=1)
        self.wait(1.5)
        self.play(FadeOut(s3))

        # ══════════════════════════════════════════
        # SCENE 4 – X = {a}
        # ══════════════════════════════════════════

        s4 = VGroup(
            MathTex(r"X=\{a\},\quad\mathcal{P}(X)=\{\emptyset,\{a\}\}", font_size=F),
            MathTex(
                r"\tau_{ind}=\{\emptyset,X\}=\{\emptyset,\{a\}\}\;\checkmark",
                font_size=F
            ).set_color(BLUE_B),
            MathTex(
                r"\tau_{dis}=\mathcal{P}(X)=\{\emptyset,\{a\}\}\;\checkmark",
                font_size=F
            ).set_color(GREEN_B),
            MathTex(r"\tau_{ind}=\tau_{dis}", font_size=F).set_color(YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        s4.move_to(RIGHT * right_x)

        for mob in s4:
            self.play(Write(mob), run_time=1)
        self.wait(1.5)
        self.play(FadeOut(s4))

        # ══════════════════════════════════════════
        # SCENE 5 – X = {a, b}
        # ══════════════════════════════════════════

        left = VGroup(
            MathTex(r"X=\{a,b\}", font_size=F),
            MathTex(r"\tau_{ind}=\{\emptyset,X\}\;\checkmark", font_size=F),
            MathTex(r"\tau_{dis}=\{\emptyset,\{a\},\{b\},\{a,b\}\}\;\checkmark", font_size=F),
            MathTex(r"\tau_a=\{\emptyset,\{a\},\{a,b\}\}\;\checkmark", font_size=F),
            MathTex(r"\tau_b=\{\emptyset,\{b\},\{a,b\}\}\;\checkmark", font_size=F),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)

        right = VGroup(
            MathTex(r"\tau_{ind}\subseteq\tau_a\subseteq\tau_{dis}", font_size=F),
            MathTex(r"\tau_{ind}\subseteq\tau_b\subseteq\tau_{dis}", font_size=F),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        right.move_to(left.get_center() + RIGHT * 0.1).align_to(left, UP)

        s5 = VGroup(left, right).arrange(RIGHT, buff=1.2)
        s5.move_to(RIGHT * right_x)

        for mob in left:
            self.play(Write(mob), run_time=1)
        for mob in right:
            self.play(Write(mob), run_time=1.5)
        self.wait(3)
